"""Quick check: do fNIRS and EEG-fNIRS coupling add information beyond the 2-channel EEG?

Linear SVM on hand-made features, 10 subject-held-out folds (same folds for every feature set).

Feature sets (one vector per 60 s trial)
  eeg       log band power of the 2 EEG channels in 6 bands + |corr| between the 2 channels per band (18)
  fnirs     after short-channel regression, for 6 long channels x (HbO, HbR): mean change vs first 5 s,
            slope, std (36) + correlation between long channels for HbO and for HbR (30)
  coupling  corr between EEG theta/alpha/beta power envelope (shifted 5 s for the hemodynamic delay)
            and HbO of each long channel (2 x 3 x 6 = 36)  -> neurovascular coupling
  hr        heart rate from the PPG (1)
Tasks: valence_cat (HV vs LV music), arousal_cat (HA vs LA music), liking_self (own rating >=6 vs <=4).
Features are z-scored within each subject ('subj') or not at all ('none'); 'subj' uses no labels.

Usage: python eeg_fnirs_music/quick_check_AI.py [--out runs/eeg_fnirs_music]
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import signal
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_AI import FS_EEG, FS_FNIRS, LONG, SIDE, load, target  # noqa: E402

BANDS = [(1, 4), (4, 8), (8, 13), (13, 20), (20, 30), (30, 45)]
ENV_BANDS = [(4, 8), (8, 13), (13, 30)]
LAG_SEC = 5.
TASKS = ['valence_cat', 'arousal_cat', 'liking_self']
SETS = {'eeg': ['eeg'], 'fnirs': ['fnirs'], 'coupling': ['coupling'], 'hr': ['hr'],
        'eeg+fnirs': ['eeg', 'fnirs'], 'eeg+fnirs+coupling': ['eeg', 'fnirs', 'coupling'],
        'all': ['eeg', 'fnirs', 'coupling', 'hr']}


def _corr_upper(x):
    c = np.corrcoef(x)
    return c[np.triu_indices(len(x), 1)]


def clean_fnirs(f):
    """f: (8, 2, T). Regress the same-side short channel out of each long channel -> (6, 2, T)."""
    out = []
    for ch in LONG:
        s = f[SIDE[ch]]
        row = []
        for k in range(2):
            y, z = f[ch, k], s[k] - s[k].mean()
            beta = (y - y.mean()) @ z / (z @ z + 1e-20)
            row.append(y - beta * z)
        out.append(row)
    return np.array(out)


def eeg_feats(x):
    sos_all = signal.butter(4, [1, 45], btype='bandpass', fs=FS_EEG, output='sos')
    x = signal.sosfiltfilt(sos_all, x)
    pw, cr = [], []
    for lo, hi in BANDS:
        y = signal.sosfiltfilt(signal.butter(4, [lo, hi], btype='bandpass', fs=FS_EEG, output='sos'), x)
        pw.extend(np.log(y.var(1) + 1e-12))
        cr.append(abs(np.corrcoef(y)[0, 1]))
    return np.r_[pw, cr]


def fnirs_feats(fc):
    T = fc.shape[-1]
    t = np.arange(T) / FS_FNIRS
    b = int(5 * FS_FNIRS)
    f = []
    for ch in range(fc.shape[0]):
        for k in range(2):
            y = fc[ch, k] * 1e3
            f += [y[b:].mean() - y[:b].mean(), np.polyfit(t, y, 1)[0], y.std()]
    f += list(_corr_upper(fc[:, 0])) + list(_corr_upper(fc[:, 1]))
    return np.array(f)


def coupling_feats(x, fc):
    step = int(FS_EEG / FS_FNIRS)
    lag = int(LAG_SEC * FS_FNIRS)
    lp = signal.butter(2, 0.2, fs=FS_FNIRS, output='sos')
    f = []
    for lo, hi in ENV_BANDS:
        y = signal.sosfiltfilt(signal.butter(4, [lo, hi], btype='bandpass', fs=FS_EEG, output='sos'), x)
        env = np.abs(signal.hilbert(y, axis=1))
        env = env[:, :env.shape[1] // step * step].reshape(2, -1, step).mean(2)
        env = signal.sosfiltfilt(lp, np.log(env + 1e-12), axis=1)
        n = min(env.shape[1], fc.shape[-1]) - lag
        for e in env:
            for ch in range(fc.shape[0]):
                f.append(np.corrcoef(e[:n], fc[ch, 0, lag:lag + n])[0, 1])
    return np.array(f)


def hr_feat(p):
    p = signal.sosfiltfilt(signal.butter(3, [0.7, 3], btype='bandpass', fs=FS_FNIRS, output='sos'), p)
    q = p[np.argmax(p.std(1))]
    fr, P = signal.welch(q, FS_FNIRS, nperseg=512)
    m = (fr >= 0.7) & (fr <= 3)
    return np.array([fr[m][np.argmax(P[m])] * 60])


def features(recs):
    F = {k: [] for k in ['eeg', 'fnirs', 'coupling', 'hr']}
    for r in recs:
        fc = clean_fnirs(r['fnirs'])
        F['eeg'].append(eeg_feats(r['eeg']))
        F['fnirs'].append(fnirs_feats(fc))
        F['coupling'].append(coupling_feats(r['eeg'], fc))
        F['hr'].append(hr_feat(r['ppg']))
    return {k: np.nan_to_num(np.array(v)) for k, v in F.items()}


def subject_z(X, groups):
    X = X.copy()
    for g in np.unique(groups):
        m = groups == g
        X[m] = (X[m] - X[m].mean(0)) / (X[m].std(0) + 1e-9)
    return X


def evaluate(X, y, groups, folds, Cs=(1e-3, 1e-2, 1e-1, 1)):
    uars = []
    for tr, va in folds:
        tr, va = tr[~np.isnan(y[tr])], va[~np.isnan(y[va])]
        best, bestC = -1, Cs[0]
        for C in Cs:          # inner 3-fold subject CV for C
            s = []
            for itr, iva in GroupKFold(3).split(X[tr], y[tr], groups[tr]):
                m = make_pipeline(StandardScaler(), LinearSVC(C=C, class_weight='balanced', max_iter=20000))
                m.fit(X[tr][itr], y[tr][itr])
                s.append(balanced_accuracy_score(y[tr][iva], m.predict(X[tr][iva])))
            if np.mean(s) > best:
                best, bestC = np.mean(s), C
        m = make_pipeline(StandardScaler(), LinearSVC(C=bestC, class_weight='balanced', max_iter=20000))
        m.fit(X[tr], y[tr])
        uars.append(balanced_accuracy_score(y[va], m.predict(X[va])))
    return np.array(uars)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=str(Path(__file__).resolve().parent.parent / 'runs' / 'eeg_fnirs_music'))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / 'features.npz'
    recs = load()
    groups = np.array([r['subject'] for r in recs])
    if cache.exists():
        F = dict(np.load(cache))
    else:
        F = features(recs)
        np.savez(cache, **F)
    print(f'{len(recs)} trials, {len(np.unique(groups))} subjects, features ' +
          ', '.join(f'{k} {v.shape[1]}' for k, v in F.items()), flush=True)

    subs = np.random.default_rng(0).permutation(np.unique(groups))
    fold_subs = np.array_split(subs, 10)
    folds = [(np.where(~np.isin(groups, s))[0], np.where(np.isin(groups, s))[0]) for s in fold_subs]

    rows = []
    for task in TASKS:
        y = target(recs, task)
        print(f'\n{task}: {int(np.nansum(y))} pos / {int(np.sum(y == 0))} neg', flush=True)
        for norm in ['none', 'subj']:
            for name, parts in SETS.items():
                X = np.hstack([F[p] for p in parts])
                if norm == 'subj':
                    X = subject_z(X, groups)
                u = evaluate(X, y, groups, folds)
                rows.append(dict(task=task, norm=norm, features=name, n_features=X.shape[1],
                                 uar_mean=round(u.mean(), 4), uar_std=round(u.std(), 4),
                                 per_fold=' '.join(f'{v:.3f}' for v in u)))
                print(f'  {norm:4s} {name:20s} UAR {u.mean():.3f} ± {u.std():.3f}', flush=True)
    with open(out / 'quick_check.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / 'folds.txt', 'w') as fh:
        for k, s in enumerate(fold_subs, 1):
            fh.write(f'fold {k}: {" ".join(s)}\n')
    print('\nSaved', out / 'quick_check.csv')


if __name__ == '__main__':
    main()
