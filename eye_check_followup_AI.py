"""Follow-up to eye_check_AI.py: finish the ICU comparisons and test them with a simple blink measure.
Blink = large 1-8 Hz deflection of the same sign on Fp1 and Fp2, absent at O1/O2. No training involved.
Also checks how well MET's EOG channel agrees with Fp1/Fp2 at all (is it a usable reference?)."""
import csv, itertools, json, warnings
import numpy as np, mne
from joblib import Parallel, delayed
from scipy import signal, stats
from eye_check_AI import CH, FS, MUSIC, OUT, clean_name, lopo
mne.set_log_level('ERROR'); warnings.filterwarnings('ignore')


def low(x, fs, a=1, b=8):
    x = signal.sosfiltfilt(signal.butter(3, [a, b], 'band', fs=fs, output='sos'), x - np.median(x, -1, keepdims=True), axis=-1)
    return x[..., ::int(fs // 128)]


def icu(p):
    mne.set_log_level('ERROR')
    r = mne.io.read_raw_edf(p, preload=False); idx = {clean_name(c): c for c in r.ch_names}
    sub, ses, t = p.name.split('_')[:3]
    return (sub, ses, 'pre' if 'pre' in t else 'post' if 'post' in t else 'during'), low(r.get_data([idx[c] for c in CH]), r.info['sfreq'])


def blinks(x, scale):
    """blinks per minute; x (8, t) Cz-referenced, scale = typical central/temporal amplitude of the SESSION"""
    fp = (x[0] + x[1]) / 2 - (x[6] + x[7]) / 2
    best = 0
    out = []
    for s in (1, -1):
        pk, _ = signal.find_peaks(s * fp, height=6 * scale, distance=int(.3 * 128))
        ok = [i for i in pk if s * x[0, i] > 2 * scale and s * x[1, i] > 2 * scale]
        out.append(len(ok))
    return max(out) / (x.shape[1] / 128 / 60)


def met(p):
    mne.set_log_level('ERROR'); warnings.filterwarnings('ignore')
    r = mne.io.read_raw_eeglab(p, preload=False); idx = {clean_name(c): c for c in r.ch_names}
    x = low(r.get_data([idx[c] for c in ('FP1', 'FP2', 'O1', 'O2', 'F7', 'F8', 'EOG')]), r.info['sfreq'])
    e = x[6]; c = lambda a: abs(np.corrcoef(a, e)[0, 1])
    return p.name.split('_')[0], c(x[0] + x[1]), c(x[4] - x[5]), c(x[2] + x[3])


def compare(V, ses, names):
    rng = np.random.default_rng(0); out = []
    for a, b in (('pre', 'during'), ('during', 'post'), ('pre', 'post')):
        for label, cols in names.items():
            A, B = (np.array([[V[(*s, ph)][c] for c in cols] for s in ses]) for ph in (a, b))
            X = np.r_[A, B]; y = np.r_[np.zeros(len(ses)), np.ones(len(ses))].astype(int); g = np.array([s[0] for s in ses] * 2)
            ba, auc = lopo(X, y, g)
            fl = rng.random((500, len(ses))) < .5
            null = Parallel(12)(delayed(lopo)(X, np.r_[f, ~f].astype(int), g) for f in fl)
            d = {}
            for s, v in zip(ses, B[:, 0] - A[:, 0]): d.setdefault(s[0], []).append(v)
            d = np.array([np.mean(v) for v in d.values()]); F = np.array(list(itertools.product([1, -1], repeat=len(d))))
            o = dict(contrast=f'{a}-{b}', signal=label, bal_acc=round(ba, 3), auc=round(auc, 3), p_perm=round((1 + sum(n[0] >= ba - 1e-9 for n in null)) / 501, 4),
                     patients_up=int((d > 0).sum()), patients_down=int((d < 0).sum()), p_change=round(float((np.abs((F * d).mean(1)) >= abs(d.mean()) - 1e-12).mean()), 4))
            print(o, flush=True); out.append(o)
    return out


if __name__ == '__main__':
    I = dict(Parallel(12)(delayed(icu)(p) for p in sorted((MUSIC / 'ds004840').glob('sub-*/**/*.edf'))))
    ses = sorted({k[:2] for k in I}); V = {}
    for s in ses:                         # same scale for all three phases of a session
        sc = np.median([np.median(np.abs(I[(*s, p)][2:6])) * 1.4826 for p in ('pre', 'during', 'post')])
        for p in ('pre', 'during', 'post'):
            x = I[(*s, p)]; V[(*s, p)] = dict(blink=blinks(x, sc), blink4=blinks(x[:, :4 * 60 * 128], sc), fp=np.log(np.median(np.abs(x[:2])) / np.median(np.abs(x[2:6]))))
    for r in csv.DictReader(open(OUT / 'icu_per_recording.csv')):
        V[(r['subject'], r['session'], r['phase'])].update({k: float(v) for k, v in r.items() if k[:3] in ('eye', 'mus', 'min')})
    for p in ('pre', 'during', 'post'): print(p, {k: round(float(np.median([V[(*s, p)][k] for s in ses])), 2) for k in ('blink', 'blink4', 'fp', 'eye_rate', 'muscle_rate', 'minutes')})
    res = compare(V, ses, {'detector eye': ['eye_mean', 'eye_rate'], 'detector muscle': ['muscle_mean', 'muscle_rate'], 'detector both': ['eye_mean', 'eye_rate', 'muscle_mean', 'muscle_rate'],
        'simple blinks/min': ['blink'], 'simple blinks/min first 4 min': ['blink4'], 'recording length only': ['minutes']})
    json.dump(res, open(OUT / 'followup.json', 'w'), indent=1)
    with open(OUT / 'icu_blinks.csv', 'w', newline='') as h:
        w = csv.writer(h); w.writerow(['subject', 'session', 'phase', 'blinks_per_min', 'blinks_per_min_first4min', 'minutes'])
        for k in sorted(V): w.writerow([*k, V[k]['blink'], V[k]['blink4'], V[k]['minutes']])
    fs = [f for d in sorted((MUSIC / 'ds008701').glob('sub-*')) for f in sorted(d.rglob('*.set'))[::10]]
    M = Parallel(12)(delayed(met)(p) for p in fs); m = np.array([x[1:] for x in M])
    print('MET |corr| of EOG with Fp1+Fp2, F7-F8, O1+O2 (median, max):', np.median(m, 0).round(2), m.max(0).round(2))
