"""Go/no-go test: can eye (or muscle) activity alone tell the music-therapy phases apart?

1. Train eye and muscle detectors on TUAR (8 ICU electrodes, 2 s windows), tested on held-out patients.
2. Check the eye detector against the real EOG channel of the MET dataset.
3. Apply both to the RAW (not wICA-cleaned) ICU recordings and classify the phase from the detector
   outputs only, leaving one patient out; p-values from swapping phases within session.
All features are scale-free (each recording is divided by its own typical amplitude).

Run:  python eye_check_AI.py      -> results/eye_check/
"""
import csv, glob, itertools, json, os, warnings
from pathlib import Path
import mne, numpy as np
from joblib import Parallel, delayed
from scipy import signal, stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

mne.set_log_level('ERROR'); warnings.filterwarnings('ignore')
HERE = Path(__file__).resolve().parent
TUAR = HERE / 'tuh_eeg/tuh_eeg_artifact/v3.0.1/edf'
MUSIC = HERE.parent / 'data/music'
OUT = HERE / 'results/eye_check'
CH = ['FP1', 'FP2', 'T3', 'T4', 'C3', 'C4', 'O1', 'O2']
ALIAS = {'T7': 'T3', 'T8': 'T4'}
FS, WIN = 128, 2.0
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
JOBS = 12


def clean_name(c):
    c = c.upper().replace('EEG ', '').split('-')[0].strip()
    return ALIAS.get(c, c)


def prep(x, fs):
    """(8, time) raw -> average reference, 1-45 Hz, 128 Hz, divided by the recording's typical amplitude."""
    from fractions import Fraction
    x = x - np.median(x, 1, keepdims=True)
    x = signal.sosfiltfilt(signal.butter(3, [1, 45], 'band', fs=fs, output='sos'), x, axis=1)
    fr = Fraction(FS / fs).limit_denominator(1000)
    x = signal.resample_poly(x, fr.numerator, fr.denominator, axis=1)
    x = x - x.mean(0)
    mad = np.median(np.abs(x), 1)
    return x / (np.median(mad[mad > 0]) * 1.4826)


def features(x):
    n = int(WIN * FS); k = x.shape[1] // n
    w = x[:, :k * n].reshape(len(x), k, n).transpose(1, 0, 2)
    f, p = signal.welch(w, FS, nperseg=n)
    bp = np.stack([np.log(p[..., (f >= a) & (f < b)].mean(-1) + 1e-6) for a, b in BANDS], -1)
    low = signal.sosfiltfilt(signal.butter(2, 8, fs=FS, output='sos'), x, axis=1)
    low = low[:, :k * n].reshape(len(x), k, n).transpose(1, 0, 2)
    z = low - low.mean(-1, keepdims=True); z = z / (z.std(-1, keepdims=True) + 1e-6)
    corr = (z[:, 0] * z[:, 1]).mean(-1)
    front = bp[:, :2].mean(1) - bp[:, 2:].mean(1)
    return np.c_[bp.reshape(k, -1), np.log(np.ptp(low, -1) + 1e-6), corr, stats.kurtosis(low[:, :2], axis=-1), front]


def tuar_one(path):
    try:
        r = mne.io.read_raw_edf(path, preload=False)
        idx = {clean_name(c): c for c in r.ch_names[::-1]}
        F = features(prep(r.get_data([idx[c] for c in CH]), r.info['sfreq']))
        eye, mus = np.zeros((2, len(F)))
        for l in open(str(path)[:-4] + '.csv'):
            a = l.strip().split(',')
            if l[0] == '#' or a[0] == 'channel' or len(a) < 4: continue
            s, e = float(a[1]), float(a[2])
            for lab, arr, ok in (('eyem', eye, a[0].startswith('FP')), ('musc', mus, True)):
                if lab in a[3] and ok:
                    i = np.arange(int(s // WIN), min(int(e // WIN) + 1, len(F)))
                    ov = np.minimum(e, (i + 1) * WIN) - np.maximum(s, i * WIN)
                    arr[i] = np.maximum(arr[i], ov)
        return F, eye, mus, path.name.split('_')[0]
    except Exception as ex:
        return f'{path.name}: {ex!r}'


def to_y(ov):      # overlap >= 0.4 s positive, 0 negative, in between dropped
    return np.where(ov >= .4, 1, np.where(ov == 0, 0, -1))


def new_model():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=.08, l2_regularization=1., class_weight='balanced', random_state=0)


def met_one(path):
    try:
        r = mne.io.read_raw_eeglab(path, preload=False)
        idx = {clean_name(c): c for c in r.ch_names}
        if 'EOG' not in idx or any(c not in idx for c in CH): return f'{path}: channels missing'
        fs = r.info['sfreq']; F = features(prep(r.get_data([idx[c] for c in CH]), fs))
        e = signal.sosfiltfilt(signal.butter(3, [1, 8], 'band', fs=fs, output='sos'), r.get_data([idx['EOG']])[0])
        n = int(WIN * fs); k = min(len(F), len(e) // n)
        return F[:k], np.ptp(e[:k * n].reshape(k, n), -1), Path(path).name.split('_')[0]
    except Exception as ex:
        return f'{path}: {ex!r}'


def icu_one(path):
    r = mne.io.read_raw_edf(path, preload=False)
    idx = {clean_name(c): c for c in r.ch_names}
    sub, ses, task = Path(path).name.split('_')[:3]
    ph = {'task-preMusicTherapy': 'pre', 'task-musicTherapy': 'during', 'task-postMusicTherapy': 'post'}[task]
    return sub, ses, ph, features(prep(r.get_data([idx[c] for c in CH]), r.info['sfreq']))


def lopo(X, y, g):
    s = np.zeros(len(y))
    for t in np.unique(g):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1., class_weight='balanced')).fit(X[g != t], y[g != t])
        s[g == t] = m.predict_proba(X[g == t])[:, 1]
    return balanced_accuracy_score(y, s > .5), roc_auc_score(y, s)


def main():
    OUT.mkdir(parents=True, exist_ok=True); res = {}
    R = Parallel(JOBS)(delayed(tuar_one)(p) for p in sorted(TUAR.rglob('*.edf')))
    print('TUAR failed:', [r for r in R if isinstance(r, str)]); R = [r for r in R if not isinstance(r, str)]
    F = np.concatenate([r[0] for r in R]); g = np.concatenate([[r[3]] * len(r[0]) for r in R])
    det = {}
    for name, k in (('eye', 1), ('muscle', 2)):
        y = to_y(np.concatenate([r[k] for r in R])); ok = y >= 0
        Fo, yo, go = F[ok], y[ok], g[ok]; s = np.zeros(len(yo))
        for tr, te in GroupKFold(5).split(Fo, yo, go): s[te] = new_model().fit(Fo[tr], yo[tr]).predict_proba(Fo[te])[:, 1]
        res[f'tuar_{name}'] = dict(patients=len(set(go)), windows=len(yo), positive=float(yo.mean()), auc=roc_auc_score(yo, s),
            bal_acc=balanced_accuracy_score(yo, s > .5), sens=float((s[yo == 1] > .5).mean()), spec=float((s[yo == 0] <= .5).mean()))
        print('TUAR', name, res[f'tuar_{name}'], flush=True); det[name] = new_model().fit(Fo, yo)

    files = []
    for d in sorted((MUSIC / 'ds008701').glob('sub-*')): files += sorted(map(str, d.rglob('*.set')))[::5]
    M = Parallel(JOBS)(delayed(met_one)(p) for p in files); bad = [m for m in M if isinstance(m, str)]; M = [m for m in M if not isinstance(m, str)]
    print('MET files ok/failed', len(M), len(bad), bad[:2])
    if M:
        per = {}
        for f, e, s in M:
            p = det['eye'].predict_proba(f)[:, 1]; big, small = e > np.quantile(e, .8), e < np.quantile(e, .4)
            per.setdefault(s, []).append((stats.spearmanr(p, e)[0], roc_auc_score(np.r_[np.ones(big.sum()), np.zeros(small.sum())], np.r_[p[big], p[small]])))
        v = np.array([np.nanmean(x, 0) for x in per.values()])
        res['met_eog'] = dict(people=len(v), spearman=float(v[:, 0].mean()), auc_large_vs_small_eog=float(v[:, 1].mean()), auc_min=float(v[:, 1].min()))
        print('MET', res['met_eog'], flush=True)

    I = Parallel(JOBS)(delayed(icu_one)(p) for p in sorted((MUSIC / 'ds004840').glob('sub-*/**/*.edf')))
    rows = []
    for sub, ses, ph, f in I:
        r = dict(subject=sub, session=ses, phase=ph, minutes=len(f) * WIN / 60)
        for n, m in det.items():
            p = m.predict_proba(f)[:, 1]
            for tag, q in (('', p), ('_first3min', p[:90]), ('_last3min', p[-90:])):
                r[f'{n}_mean{tag}'] = q.mean(); r[f'{n}_rate{tag}'] = (q > .5).mean()
        rows.append(r)
    with open(OUT / 'icu_per_recording.csv', 'w', newline='') as h:
        w = csv.DictWriter(h, rows[0].keys()); w.writeheader(); w.writerows(rows)
    by = {(r['subject'], r['session'], r['phase']): r for r in rows}; ses = sorted({k[:2] for k in by})
    for ph in ('pre', 'during', 'post'):
        print(ph, {k: round(float(np.mean([by[(*s, ph)][k] for s in ses])), 3) for k in ('eye_rate', 'muscle_rate', 'eye_rate_first3min', 'eye_rate_last3min')})
    rng = np.random.default_rng(0); out = []
    for a, b in (('pre', 'during'), ('during', 'post'), ('pre', 'post')):
        for tag in ('', '_first3min', '_last3min'):
            for sig, names in (('eye', ['eye']), ('muscle', ['muscle']), ('eye+muscle', ['eye', 'muscle'])):
                cols = [f'{n}_{s}{tag}' for n in names for s in ('mean', 'rate')]
                A = np.array([[by[(*s, a)][c] for c in cols] for s in ses]); B = np.array([[by[(*s, b)][c] for c in cols] for s in ses])
                X = np.r_[A, B]; y = np.r_[np.zeros(len(ses)), np.ones(len(ses))].astype(int); gg = np.array([s[0] for s in ses] * 2)
                ba, auc = lopo(X, y, gg); null = []
                for _ in range(1000):
                    fl = rng.random(len(ses)) < .5; yy = np.r_[fl, ~fl].astype(int); null.append(lopo(X, yy, gg)[0])
                d = {}                      # patient-level mean change, exact sign-flip test
                for s, x in zip(ses, B[:, 0] - A[:, 0]): d.setdefault(s[0], []).append(x)
                d = np.array([np.mean(x) for x in d.values()]); flips = np.array(list(itertools.product([1, -1], repeat=len(d))))
                out.append(dict(contrast=f'{a}-{b}', part=tag.strip('_') or 'whole', signal=sig, bal_acc=ba, auc=auc,
                    p_perm=(1 + sum(n >= ba - 1e-9 for n in null)) / 1001, mean_change=d.mean(), patients_up=int((d > 0).sum()), patients=len(d),
                    p_change=float((np.abs((flips * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())))
                print({k: round(v, 3) if isinstance(v, float) else v for k, v in out[-1].items()}, flush=True)
    res['icu'] = out; json.dump(res, open(OUT / 'summary.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
