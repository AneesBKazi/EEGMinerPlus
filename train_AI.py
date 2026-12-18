"""Train and cross-validate EEGminer models and the deep learning baselines, following the
EEGminer paper (Ludwig et al. 2024, J. Neural Eng. 21 036010, secs. 3.5, 4.1-4.3).

Procedure per fold (10 random folds with held-out subjects):
  * training trials: oversample the minority class; long recordings are cut into random windows,
    each recording sampled --samples-per-recording times per epoch; each input is standardized
  * EEGminer (mag / corr / plv): SGD + Nesterov, momentum 0.99 on the generalized Gaussian filters
    and 0.9 on the classifier, lr 2e-3 with cosine decay to 0, batch 256,
    loss = MSE + L1 penalty on the classifier weights
  * baselines (shallownet / eegnet / syncnet / spdnet): Adam, 100 epochs, binary cross-entropy
  * validation at the END of training: each held-out recording is cut into consecutive
    non-overlapping windows, predictions are averaged per recording, metric = UAR

Outputs in --out (default runs/<task>_<model>):
  config.json, folds.json
  fold<k>/<ModelClass>_<task>_f<k>.pt     model state_dict (works with interpret.py)
  fold<k>/metrics.json, predictions.csv, history.csv
  summary.json                            mean +- std over completed folds
Completed folds are skipped when re-running into the same --out (use --overwrite to redo).

Examples
  python train_AI.py --data prepared/stew.pkl --model corr                 # all 10 folds
  python train_AI.py --data prepared/stew.pkl --model mag --folds 1 2 3    # a subset of folds
  python train_AI.py --data prepared/fm.pkl --model corr --epochs 50       # override the preset
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from scipy import signal
from torch import nn, optim

from eeg_data_AI import (load_prepared, make_subject_folds, fold_indices, oversample, window_samples,
                      eval_window_starts, standardize, classification_metrics, write_json,
                      read_json)

EEGMINER = ['mag', 'corr', 'plv']
# Montage-agnostic EEGminer on 19 virtual 10-20 sites (eegminer_plus_AI.py); same training recipe.
VIRTUAL_MODELS = ['vmag', 'vcorr', 'vplv']
BASELINES = ['shallownet', 'eegnet', 'syncnet', 'spdnet']

# Task presets from the paper. window_sec None = whole trials (MyBrainTunes 30 s trials).
TASKS = {
    'music_rest':  dict(epochs=5000, window_sec=None, samples_per_recording=1),
    'female_male': dict(epochs=300, window_sec=None, samples_per_recording=1),
    'emotion':     dict(epochs=1200, window_sec=20., samples_per_recording=9),
    'workload':    dict(epochs=5000, window_sec=20., samples_per_recording=8),
}
# Not in the paper: OpenNeuro ds004504 dementia tasks (one ~13 min recording per subject).
# Same windowing/epochs as the workload task, which also has one long recording per class/subject.
for _t in ['ad_cn', 'ftd_cn', 'ad_ftd', 'cn_ad', 'cn_ftd', 'ftd_ad']:
    TASKS[_t] = dict(epochs=5000, window_sec=20., samples_per_recording=8)
# Not in the paper: music datasets (see music_loaders_AI.py). ds002721 uses the paper's
# 'music_rest' preset (whole 16 s trials). ICU therapy phases: long recordings like workload.
# Song-level emotion/enjoyment: many ~2 min recordings like SEED, so the emotion preset.
for _a in ['pre', 'during', 'post']:
    for _b in ['pre', 'during', 'post']:
        TASKS[f'therapy_{_a}_{_b}'] = dict(epochs=5000, window_sec=20., samples_per_recording=8)
TASKS['music_valence'] = dict(epochs=1200, window_sec=20., samples_per_recording=9)
TASKS['music_enjoyment'] = dict(epochs=1200, window_sec=20., samples_per_recording=9)
# New music datasets: PhysioNet auditory reuses 'music_rest' (16 s segments, like ds002721).
# Familiarity (12.8 s trials) and head-mounted display (16 s segments): whole trials too.
TASKS['music_familiarity'] = dict(epochs=5000, window_sec=None, samples_per_recording=1)
TASKS['phmd_phone'] = dict(epochs=5000, window_sec=None, samples_per_recording=1)
GENERIC_TASK = dict(epochs=300, window_sec=None, samples_per_recording=1)


def resolve_config(args, ds):
    """Combine task preset, model defaults from the paper and command-line overrides."""
    task = ds['task']
    cfg = dict(TASKS.get(task, GENERIC_TASK))
    m = args.model
    if m in EEGMINER or m in VIRTUAL_MODELS:
        m = m.lstrip('v') if m in VIRTUAL_MODELS else m
        cfg.update(optimizer='sgd', lr=2e-3, batch_size=256, loss='mse')
        # L1 (lasso) penalty, paper sec. 3.5. The PLV value is not reported; we use 3e-3.
        cfg['l1'] = 2e-3 if m == 'mag' else (3e-2 if (m == 'corr' and task == 'emotion') else 3e-3)
    else:
        cfg.update(epochs=100, loss='bce', l1=0., optimizer='riemannian_adam' if m == 'spdnet' else 'adam')
        cfg.update({'shallownet': dict(lr=1e-3, batch_size=16),
                    'eegnet': dict(lr=1e-3, batch_size=16),
                    'syncnet': dict(lr=2e-3, batch_size=10),
                    'spdnet': dict(lr=1e-3, batch_size=30)}[m])
    for key in ['epochs', 'lr', 'batch_size', 'l1', 'window_sec', 'samples_per_recording']:
        val = getattr(args, key)
        if val is not None:
            cfg[key] = val
    if args.whole_trials:
        cfg['window_sec'] = None
    return cfg


def build_model(name, in_shape, task, fs=128., ch_names=None):
    """in_shape = [channels, time samples]. EEGminer models assume fs = 128 Hz.
    Virtual-montage models (vmag/vcorr/vplv) also need the channel names."""
    if (name in EEGMINER or name in VIRTUAL_MODELS) and fs != 128:
        raise ValueError(f'EEGminer models assume 128 Hz input; data is {fs:g} Hz. '
                         'Re-run prepare_data_AI.py with --target-fs 128.')
    from EEGminer import MagEEGminer, CorrEEGminer, PLVEEGminer
    from baselines import ShallowConvNet, EEGNet, SyncNet, SPDNet
    if name in VIRTUAL_MODELS:
        from eegminer_plus_AI import EEGminerPlus
        if ch_names is None:
            raise ValueError(f'{name} needs the channel names of the dataset')
        return EEGminerPlus(name[1:], in_shape, 1, list(ch_names), fs).float()
    if name == 'mag':
        model = MagEEGminer(in_shape, 1)
    elif name == 'corr':
        model = CorrEEGminer(in_shape, 1)
    elif name == 'plv':
        model = PLVEEGminer(in_shape, 1)
    elif name == 'shallownet':
        model = ShallowConvNet(in_shape, 1, dropout=0.5)
    elif name == 'eegnet':
        model = EEGNet(in_shape, 1, dropout=0.25, n_filters=8 if task == 'female_male' else 4)
    elif name == 'syncnet':
        model = SyncNet(in_shape, 1, dropout=0.25 if task == 'emotion' else 0.)
    elif name == 'spdnet':
        # BiMap layers need n_hidden <= channels (datasets with < 14 channels, e.g. ICU 8, PhysioNet 4)
        model = SPDNet(in_shape, 1, n_hidden=min(16 if task == 'emotion' else 14, in_shape[0]))
    else:
        raise ValueError(name)
    # The filter module builds float64 tensors from numpy; cast everything to float32.
    return model.float()


def make_optimizer(model, name, cfg):
    if cfg['optimizer'] == 'sgd':  # EEGminer, as in optimizer.py
        filt = [model.filter.f_mean, model.filter.bandwidth, model.filter.shape, model.filter.group_delay]
        filt_ids = {id(p) for p in filt}
        rest = [p for p in model.parameters() if id(p) not in filt_ids]
        opt = optim.SGD([{'params': filt, 'lr': cfg['lr'], 'weight_decay': 0., 'momentum': 0.99, 'nesterov': True},
                         {'params': rest, 'lr': cfg['lr'], 'weight_decay': 0., 'momentum': 0.9, 'nesterov': True}])
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg['epochs'] - 1), eta_min=0)
        return opt, sched
    if cfg['optimizer'] == 'riemannian_adam':
        import geoopt
        return geoopt.optim.RiemannianAdam(model.parameters(), lr=cfg['lr'], weight_decay=0.), None
    return optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=0.), None


def spdnet_prefilter(data, fs):
    """Paper: band-pass 4-40 Hz before computing the SPDNet covariance matrix."""
    sos = signal.butter(3, [4 / (fs / 2), 40 / (fs / 2)], btype='bandpass', output='sos')
    return [signal.sosfiltfilt(sos, x, axis=-1).astype(np.float32) for x in data]


@torch.no_grad()
def predict_recordings(model, data, indices, w, batch_size=64):  # 256 ran out of GPU memory (shallownet, 128 channels)
    """Average window predictions per recording. data: list of (C, T) tensors on the model device."""
    model.eval()
    jobs = [(k, s) for k, i in enumerate(indices) for s in eval_window_starts(data[i].shape[-1], w)]
    sums = np.zeros(len(indices))
    counts = np.zeros(len(indices))
    for b in range(0, len(jobs), batch_size):
        chunk = jobs[b:b + batch_size]
        x = torch.stack([data[indices[k]][:, s:s + w] for k, s in chunk])
        p = model(standardize(x)).squeeze(-1).float().cpu().numpy()
        for (k, _), pk in zip(chunk, p):
            sums[k] += pk
            counts[k] += 1
    return sums / counts


def train_fold(fold, ds, data, train_idx, val_idx, cfg, args, out_dir, device):
    rng = np.random.default_rng(args.seed + fold)
    torch.manual_seed(args.seed + fold)
    labels = ds['label']
    w = window_samples(ds, cfg['window_sec'])
    model = build_model(args.model, [data[0].shape[0], w], ds['task'], ds['fs'], ds.get('ch_names'))
    if args.init:
        from eegminer_plus_AI import load_pretrained_filters
        n = load_pretrained_filters(model, args.init)
        if n == 0:
            raise ValueError(f'No filter parameters loaded from {args.init}')
    model = model.to(device)
    opt, sched = make_optimizer(model, args.model, cfg)
    criterion = nn.MSELoss() if cfg['loss'] == 'mse' else nn.BCELoss()
    y_all = torch.tensor(labels, dtype=torch.float32, device=device)
    bs = cfg['batch_size']

    history = []
    t0 = time.time()
    for epoch in range(cfg['epochs']):
        model.train()
        order = np.concatenate([oversample(train_idx, labels, rng)] * cfg['samples_per_recording'])
        order = order[rng.permutation(len(order))]
        n_batches = len(order) // bs + (1 if len(order) % bs >= 2 else 0)  # BatchNorm needs >= 2
        losses = []
        for b in range(n_batches):
            idx = order[b * bs:(b + 1) * bs]
            crops = []
            for i in idx:
                n_t = data[i].shape[-1]
                s = 0 if n_t == w else int(rng.integers(0, n_t - w + 1))
                crops.append(data[i][:, s:s + w])
            x = standardize(torch.stack(crops))
            pred = model(x).squeeze(-1)
            loss = criterion(pred, y_all[idx])
            if cfg['l1'] > 0:
                loss = loss + cfg['l1'] * model.fc_out.weight.abs().sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        lr = opt.param_groups[0]['lr']
        if sched is not None:
            sched.step()
        row = dict(epoch=epoch + 1, loss=float(np.mean(losses)), lr=lr)
        last = epoch + 1 == cfg['epochs']
        if args.eval_every and ((epoch + 1) % args.eval_every == 0) and not last:
            p = predict_recordings(model, data, val_idx, w)
            row['val_uar'] = classification_metrics(labels[val_idx], p)['uar']
        history.append(row)
        if (epoch + 1) % args.log_every == 0 or epoch == 0 or last:
            extra = f" val_uar {row['val_uar']:.3f}" if 'val_uar' in row else ''
            print(f'  fold {fold} epoch {epoch + 1}/{cfg["epochs"]} loss {row["loss"]:.4f} '
                  f'lr {lr:.2e}{extra} ({time.time() - t0:.0f} s)', flush=True)

    # Final evaluation at the end of training (paper reports end-of-training UAR)
    p_val = predict_recordings(model, data, val_idx, w)
    metrics = {'fold': fold, 'model': args.model, 'task': ds['task'],
               'val': classification_metrics(labels[val_idx], p_val),
               'n_train_recordings': int(len(train_idx)), 'n_val_recordings': int(len(val_idx)),
               'n_val_subjects': int(len(np.unique(ds['subject'][val_idx]))),
               'window_samples': int(w), 'train_seconds': round(time.time() - t0, 1),
               'n_params': int(sum(p.numel() for p in model.parameters() if p.requires_grad))}
    if not args.no_train_metrics:
        metrics['train'] = classification_metrics(labels[train_idx], predict_recordings(model, data, train_idx, w))

    fold_dir = out_dir / f'fold{fold}'
    fold_dir.mkdir(parents=True, exist_ok=True)
    ckpt = fold_dir / f'{type(model).__name__}_{ds["task"]}_f{fold}.pt'
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, ckpt)
    metrics['checkpoint'] = ckpt.name
    write_json(fold_dir / 'metrics.json', metrics)
    with open(fold_dir / 'predictions.csv', 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['rec_id', 'subject', 'label', 'prob'])
        for i, p in zip(val_idx, p_val):
            wr.writerow([ds['rec_id'][i], ds['subject'][i], int(labels[i]), f'{p:.6f}'])
    with open(fold_dir / 'history.csv', 'w', newline='') as f:
        keys = sorted({k for r in history for k in r}, key=['epoch', 'loss', 'lr', 'val_uar'].index)
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(history)
    return metrics


def summarize(out_dir):
    folds = sorted(out_dir.glob('fold*/metrics.json'))
    if not folds:
        return None
    ms = [read_json(f) for f in folds]
    summary = {'n_folds': len(ms), 'folds': [m['fold'] for m in ms]}
    for split in ['val', 'train']:
        if all(split in m for m in ms):
            for key in ['uar', 'auc', 'acc']:
                vals = np.array([m[split][key] for m in ms])
                summary[f'{split}_{key}_mean'] = float(np.nanmean(vals))
                summary[f'{split}_{key}_std'] = float(np.nanstd(vals))
                summary[f'{split}_{key}_per_fold'] = vals.tolist()
    write_json(out_dir / 'summary.json', summary)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True, help='prepared dataset from prepare_data_AI.py')
    ap.add_argument('--model', required=True, choices=EEGMINER + VIRTUAL_MODELS + BASELINES)
    ap.add_argument('--init', help='checkpoint (.pt) to initialise the learnable filters from '
                                   '(pretraining; only filter parameters are copied)')
    ap.add_argument('--out', help='run directory (default runs/<task>_<model>)')
    ap.add_argument('--folds-from', help='reuse folds.json from another run directory (same subject split)')
    ap.add_argument('--n-folds', type=int, default=10)
    ap.add_argument('--folds', type=int, nargs='+', help='fold numbers to run (1-based, default all)')
    ap.add_argument('--seed', type=int, default=0, help='seed for the fold split and training')
    # Overrides of paper settings
    ap.add_argument('--epochs', type=int)
    ap.add_argument('--lr', type=float)
    ap.add_argument('--batch-size', type=int)
    ap.add_argument('--l1', type=float, help='L1 penalty on classifier weights')
    ap.add_argument('--window-sec', type=float, help='training/eval window length in seconds')
    ap.add_argument('--whole-trials', action='store_true', help='use whole trials, no windowing')
    ap.add_argument('--samples-per-recording', type=int, help='random windows per recording per epoch')
    # Misc
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--log-every', type=int, default=50)
    ap.add_argument('--eval-every', type=int, default=0,
                    help='also report validation UAR every N epochs (monitoring only)')
    ap.add_argument('--no-train-metrics', action='store_true', help='skip end-of-training train-set metrics')
    ap.add_argument('--overwrite', action='store_true', help='re-run folds that already finished')
    args = ap.parse_args()

    ds = load_prepared(args.data)
    cfg = resolve_config(args, ds)
    out_dir = Path(args.out or f'runs/{ds["task"]}_{args.model}')
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fold split: reuse the saved one so all models in a run directory share folds
    folds_path = out_dir / 'folds.json'
    if args.folds_from:
        fold_info = read_json(Path(args.folds_from) / 'folds.json')
        write_json(folds_path, fold_info)
        folds = fold_info['folds']
    elif folds_path.exists():
        folds = read_json(folds_path)['folds']
    else:
        folds = make_subject_folds(ds['subject'], args.n_folds, args.seed)
        write_json(folds_path, {'n_folds': args.n_folds, 'seed': args.seed, 'folds': folds})
    write_json(out_dir / 'config.json', {'data': str(Path(args.data).resolve()), 'model': args.model,
                                         'task': ds['task'], 'classes': ds.get('classes'),
                                         'fs': ds['fs'], 'n_channels': int(ds['data'][0].shape[0]),
                                         'seed': args.seed, 'init': args.init, **cfg})

    data = ds['data']
    if args.model == 'spdnet':
        data = spdnet_prefilter(data, ds['fs'])
    data = [torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(args.device) for x in data]

    print(f'Task {ds["task"]} | model {args.model} | {len(data)} recordings, '
          f'{len(np.unique(ds["subject"]))} subjects, {data[0].shape[0]} channels | '
          f'window {window_samples(ds, cfg["window_sec"])} samples | device {args.device}')
    print('Config: ' + ', '.join(f'{k}={v}' for k, v in cfg.items()))

    for fold in args.folds or range(1, len(folds) + 1):
        if (out_dir / f'fold{fold}' / 'metrics.json').exists() and not args.overwrite:
            print(f'Fold {fold}: already done, skipping')
            continue
        train_idx, val_idx = fold_indices(ds['subject'], folds[fold - 1])
        print(f'Fold {fold}/{len(folds)}: {len(train_idx)} train / {len(val_idx)} val recordings '
              f'({len(folds[fold - 1])} held-out subjects)')
        m = train_fold(fold, ds, data, train_idx, val_idx, cfg, args, out_dir, args.device)
        tr = f", train UAR {m['train']['uar']:.3f}" if 'train' in m else ''
        print(f'Fold {fold}: val UAR {m["val"]["uar"]:.3f}, AUC {m["val"]["auc"]:.3f}{tr}')

    s = summarize(out_dir)
    if s:
        print(f'\n{out_dir}: val UAR {s["val_uar_mean"]:.3f} +- {s["val_uar_std"]:.3f} '
              f'over {s["n_folds"]} folds')


if __name__ == '__main__':
    main()
