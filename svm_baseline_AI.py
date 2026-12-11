"""Linear SVM baselines from the EEGminer paper (sec. 4.3), evaluated with the same
subject-independent folds as train_AI.py.

Features, computed on each standardized window after filtering in canonical EEG bands
(delta 1-4, theta 4-8, alpha 8-13, beta1 13-20, beta2 20-30, gamma 30-45 Hz):
  mag   band magnitude (RMS) of every channel in every band: channels x 6 features (84 for 14 ch)
  corr  |Pearson correlation| between all channel-band signals, within and across bands:
        (6C choose 2) features (3486 for 14 ch)
Features are standardized and fed to a linear SVM with balanced class weights. Long recordings are
cut into consecutive non-overlapping windows; the SVM decision values are averaged per recording.

Examples
  python svm_baseline_AI.py --data prepared/stew.pkl --features corr
  python svm_baseline_AI.py --data prepared/stew.pkl --features mag --folds-from runs/workload_corr
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from scipy import signal
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from eeg_data_AI import (load_prepared, make_subject_folds, fold_indices, window_samples,
                      eval_window_starts, classification_metrics, write_json, read_json)
from train_AI import TASKS, GENERIC_TASK, summarize

BANDS = [(1, 4), (4, 8), (8, 13), (13, 20), (20, 30), (30, 45)]


def window_features(windows, fs, kind, chunk=256):
    """windows: (n, C, W) -> (n, n_features)"""
    soses = [signal.butter(3, [lo / (fs / 2), min(hi, 0.99 * fs / 2) / (fs / 2)], btype='bandpass', output='sos')
             for lo, hi in BANDS]
    feats = []
    for b in range(0, len(windows), chunk):
        x = windows[b:b + chunk].astype(np.float64)
        x = (x - x.mean(axis=(1, 2), keepdims=True)) / (x.std(axis=(1, 2), keepdims=True) + 1e-8)
        f = np.stack([signal.sosfiltfilt(s, x, axis=-1) for s in soses], axis=1)  # (n, bands, C, W)
        if kind == 'mag':
            feats.append(np.sqrt((f ** 2).mean(-1)).reshape(len(x), -1))
        else:
            z = f.reshape(len(x), -1, f.shape[-1])  # (n, bands*C, W)
            z = (z - z.mean(-1, keepdims=True)) / (z.std(-1, keepdims=True) + 1e-8)
            r = np.abs(z @ z.transpose(0, 2, 1) / z.shape[-1])
            iu = np.triu_indices(r.shape[-1], k=1)
            feats.append(r[:, iu[0], iu[1]])
    return np.concatenate(feats).astype(np.float32)


def recording_windows(ds, indices, w):
    """All consecutive non-overlapping windows of the given recordings, plus their owner index."""
    wins, owner = [], []
    for k, i in enumerate(indices):
        x = ds['data'][i]
        for s in eval_window_starts(x.shape[-1], w):
            wins.append(x[:, s:s + w])
            owner.append(k)
    return np.stack(wins), np.array(owner)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True)
    ap.add_argument('--features', required=True, choices=['mag', 'corr'])
    ap.add_argument('--out', help='run directory (default runs/<task>_svm_<features>)')
    ap.add_argument('--folds-from', help='reuse folds.json from this run directory')
    ap.add_argument('--n-folds', type=int, default=10)
    ap.add_argument('--folds', type=int, nargs='+')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--window-sec', type=float)
    ap.add_argument('--whole-trials', action='store_true')
    ap.add_argument('--C', type=float, default=1.0, help='SVM regularization (not reported in the paper)')
    args = ap.parse_args()

    ds = load_prepared(args.data)
    window_sec = TASKS.get(ds['task'], GENERIC_TASK)['window_sec']
    if args.window_sec is not None:
        window_sec = args.window_sec
    if args.whole_trials:
        window_sec = None
    w = window_samples(ds, window_sec)
    model_name = f'svm_{args.features}'
    out_dir = Path(args.out or f'runs/{ds["task"]}_{model_name}')
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.folds_from:
        fold_info = read_json(Path(args.folds_from) / 'folds.json')
    elif (out_dir / 'folds.json').exists():
        fold_info = read_json(out_dir / 'folds.json')
    else:
        fold_info = {'n_folds': args.n_folds, 'seed': args.seed,
                     'folds': make_subject_folds(ds['subject'], args.n_folds, args.seed)}
    write_json(out_dir / 'folds.json', fold_info)
    folds = fold_info['folds']
    write_json(out_dir / 'config.json', {'data': str(Path(args.data).resolve()), 'model': model_name,
                                         'task': ds['task'], 'fs': ds['fs'], 'window_sec': window_sec,
                                         'C': args.C, 'bands': BANDS})

    print(f'Computing {args.features} features for {len(ds["data"])} recordings (window {w} samples)...')
    t0 = time.time()
    all_idx = np.arange(len(ds['data']))
    wins, owner = recording_windows(ds, all_idx, w)
    X = window_features(wins, ds['fs'], args.features)
    del wins
    print(f'{X.shape[0]} windows x {X.shape[1]} features in {time.time() - t0:.0f} s')
    labels = ds['label']

    for fold in args.folds or range(1, len(folds) + 1):
        t0 = time.time()
        train_idx, val_idx = fold_indices(ds['subject'], folds[fold - 1])
        tr_mask = np.isin(owner, train_idx)
        clf = make_pipeline(StandardScaler(), LinearSVC(C=args.C, class_weight='balanced', max_iter=20000))
        clf.fit(X[tr_mask], labels[owner[tr_mask]])

        def per_recording(indices):
            d = clf.decision_function(X[np.isin(owner, indices)])
            own = owner[np.isin(owner, indices)]
            pos = {r: k for k, r in enumerate(indices)}
            sums = np.zeros(len(indices))
            cnt = np.zeros(len(indices))
            np.add.at(sums, [pos[o] for o in own], d)
            np.add.at(cnt, [pos[o] for o in own], 1)
            return sums / cnt

        d_val = per_recording(val_idx)
        # Decision value > 0 -> class 1; shift by 0.5 so classification_metrics' threshold applies.
        metrics = {'fold': fold, 'model': model_name, 'task': ds['task'],
                   'val': classification_metrics(labels[val_idx], d_val + 0.5),
                   'train': classification_metrics(labels[train_idx], per_recording(train_idx) + 0.5),
                   'n_train_recordings': int(len(train_idx)), 'n_val_recordings': int(len(val_idx)),
                   'n_features': int(X.shape[1]), 'train_seconds': round(time.time() - t0, 1)}
        fold_dir = out_dir / f'fold{fold}'
        fold_dir.mkdir(exist_ok=True)
        write_json(fold_dir / 'metrics.json', metrics)
        with open(fold_dir / 'predictions.csv', 'w', newline='') as f:
            wr = csv.writer(f)
            wr.writerow(['rec_id', 'subject', 'label', 'decision'])
            for i, d in zip(val_idx, d_val):
                wr.writerow([ds['rec_id'][i], ds['subject'][i], int(labels[i]), f'{d:.6f}'])
        print(f'Fold {fold}: val UAR {metrics["val"]["uar"]:.3f}, train UAR {metrics["train"]["uar"]:.3f}')

    s = summarize(out_dir)
    print(f'\n{out_dir}: val UAR {s["val_uar_mean"]:.3f} +- {s["val_uar_std"]:.3f} over {s["n_folds"]} folds')


if __name__ == '__main__':
    main()
