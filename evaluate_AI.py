"""Testing and evaluation of trained runs (output directories of train_AI.py / svm_baseline_AI.py).

Commands
  summary  RUN [RUN ...]
      Table of cross-validated validation UAR / AUC (mean +- std over folds), like the paper's Table 1.
  compare  RUN_A RUN_B [--independent]
      t-test between the per-fold UARs of two runs (paper sec. 4.4, n = number of folds).
      Paired by default (requires identical folds); --independent for Welch's t-test.
  predict  RUN [--data PREPARED] [--out CSV]
      Without --data: re-evaluate every fold's saved checkpoint on its own held-out subjects
      (reproduces the cross-validation numbers from the checkpoints).
      With --data: test on a new prepared dataset; the predictions of all fold models are
      averaged (ensemble) per recording, and metrics are reported when labels are present.

Examples
  python evaluate_AI.py summary runs/workload_*
  python evaluate_AI.py compare runs/workload_corr runs/workload_eegnet
  python evaluate_AI.py predict runs/workload_corr --data prepared/stew_test.pkl --out test_preds.csv
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from scipy import stats

from eeg_data_AI import load_prepared, read_json, fold_indices, classification_metrics, window_samples


def fold_metrics(run):
    run = Path(run)
    ms = {}
    for f in sorted(run.glob('fold*/metrics.json')):
        m = read_json(f)
        ms[int(m['fold'])] = m
    if not ms:
        raise SystemExit(f'{run}: no finished folds (fold*/metrics.json)')
    return ms


def cmd_summary(args):
    rows = []
    for run in args.runs:
        run = Path(run)
        if not (run / 'config.json').exists():
            continue
        cfg = read_json(run / 'config.json')
        ms = fold_metrics(run)
        uar = np.array([m['val']['uar'] for m in ms.values()])
        auc = np.array([m['val']['auc'] for m in ms.values()])
        tr = [m['train']['uar'] for m in ms.values() if 'train' in m]
        params = next(iter(ms.values())).get('n_params', next(iter(ms.values())).get('n_features', ''))
        rows.append([run.name, cfg['task'], cfg['model'], str(params), str(len(ms)),
                     f'{uar.mean():.3f} +- {uar.std():.3f}', f'{np.nanmean(auc):.3f} +- {np.nanstd(auc):.3f}',
                     f'{np.mean(tr):.3f}' if tr else '-'])
    header = ['run', 'task', 'model', 'params', 'folds', 'val UAR', 'val AUC', 'train UAR']
    widths = [max(len(r[i]) for r in rows + [header]) for i in range(len(header))]
    for r in [header] + rows:
        print('  '.join(c.ljust(wd) for c, wd in zip(r, widths)))


def cmd_compare(args):
    a, b = fold_metrics(args.run_a), fold_metrics(args.run_b)
    common = sorted(set(a) & set(b))
    if len(common) < 2:
        raise SystemExit('need at least 2 folds finished in both runs')
    ua = np.array([a[k]['val']['uar'] for k in common])
    ub = np.array([b[k]['val']['uar'] for k in common])
    print(f'{Path(args.run_a).name}: {ua.mean():.3f} +- {ua.std():.3f}')
    print(f'{Path(args.run_b).name}: {ub.mean():.3f} +- {ub.std():.3f}')
    if args.independent:
        t, p = stats.ttest_ind(ua, ub, equal_var=False)
        kind = "Welch's t-test"
    else:
        fa = read_json(Path(args.run_a) / 'folds.json')['folds']
        fb = read_json(Path(args.run_b) / 'folds.json')['folds']
        if fa != fb:
            raise SystemExit('runs use different folds; re-run with the same folds (copy folds.json '
                             'into the run directory before training) or use --independent')
        t, p = stats.ttest_rel(ua, ub)
        kind = 'paired t-test'
    print(f'{kind} over {len(common)} folds: t = {t:.2f}, p = {p:.3g}')


def cmd_predict(args):
    from train_AI import build_model, predict_recordings, spdnet_prefilter
    run = Path(args.run)
    cfg = read_json(run / 'config.json')
    if cfg['model'].startswith('svm'):
        raise SystemExit('predict supports neural models only; SVM folds keep no fitted model')
    ms = fold_metrics(run)
    device = args.device
    external = args.data is not None
    ds = load_prepared(args.data or cfg['data'])
    if ds['data'][0].shape[0] != cfg['n_channels']:
        raise SystemExit(f'data has {ds["data"][0].shape[0]} channels, model expects {cfg["n_channels"]}')
    w = window_samples(ds, cfg['window_sec'])
    data = spdnet_prefilter(ds['data'], ds['fs']) if cfg['model'] == 'spdnet' else ds['data']
    data = [torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(device) for x in data]
    folds = read_json(run / 'folds.json')['folds']

    probs = {}  # fold -> (indices, probabilities)
    for k, m in ms.items():
        model = build_model(cfg['model'], [cfg['n_channels'], w], cfg['task'], ds['fs'])
        state = torch.load(run / f'fold{k}' / m['checkpoint'], map_location='cpu')
        model.load_state_dict(state)
        model = model.float().to(device)
        idx = np.arange(len(data)) if external else fold_indices(ds['subject'], folds[k - 1])[1]
        probs[k] = (idx, predict_recordings(model, data, idx, w))

    rows = []
    if external:
        p = np.mean([pr for _, pr in probs.values()], axis=0)
        has_labels = 'label' in ds and len(np.unique(ds['label'])) == 2
        print(f'Ensemble of {len(probs)} fold models on {len(p)} recordings from {args.data}')
        if has_labels:
            m = classification_metrics(ds['label'], p)
            print(f'  UAR {m["uar"]:.3f}  AUC {m["auc"]:.3f}  acc {m["acc"]:.3f}')
            per_fold = [classification_metrics(ds['label'], pr)['uar'] for _, pr in probs.values()]
            print(f'  single-fold models: UAR {np.mean(per_fold):.3f} +- {np.std(per_fold):.3f}')
        for i, pi in enumerate(p):
            rows.append([ds['rec_id'][i], ds['subject'][i], int(ds['label'][i]) if has_labels else '', f'{pi:.6f}'])
    else:
        uars = []
        for k, (idx, pr) in probs.items():
            m = classification_metrics(ds['label'][idx], pr)
            uars.append(m['uar'])
            print(f'  fold {k}: UAR {m["uar"]:.3f} (saved: {ms[k]["val"]["uar"]:.3f})')
            rows += [[ds['rec_id'][i], ds['subject'][i], int(ds['label'][i]), f'{pi:.6f}', k] for i, pi in zip(idx, pr)]
        print(f'Cross-validated UAR {np.mean(uars):.3f} +- {np.std(uars):.3f}')
    if args.out:
        with open(args.out, 'w', newline='') as f:
            wr = csv.writer(f)
            wr.writerow(['rec_id', 'subject', 'label', 'prob'] + ([] if external else ['fold']))
            wr.writerows(rows)
        print(f'Wrote {args.out}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('summary')
    s.add_argument('runs', nargs='+')
    c = sub.add_parser('compare')
    c.add_argument('run_a')
    c.add_argument('run_b')
    c.add_argument('--independent', action='store_true')
    p = sub.add_parser('predict')
    p.add_argument('run')
    p.add_argument('--data')
    p.add_argument('--out')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    {'summary': cmd_summary, 'compare': cmd_compare, 'predict': cmd_predict}[args.cmd](args)


if __name__ == '__main__':
    main()
