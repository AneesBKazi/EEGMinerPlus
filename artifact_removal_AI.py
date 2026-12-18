"""Does accuracy survive once eye and muscle activity is removed?  Fast test with linear models.

Tasks: ICU therapy (3 contrasts, equal length per session, suspect session left out), Alzheimer's vs healthy (RAW
recordings), workload (STEW), rest vs music (ds002721). No wICA: raw data, 1-45 Hz, average reference, 128 Hz, 2 s windows.
Eye/muscle scores per window come from detectors trained on TUAR with the same electrodes.

Conditions
  artifact only  classify from the eye/muscle scores alone
  none           EEG features, nothing removed
  drop Fp        without the two forehead electrodes
  regress        forehead signals regressed out of every other electrode, then dropped (also removes some brain signal)
  matched        only windows whose eye AND muscle scores are matched between the classes within each person
                 (Alzheimer's is between people: cleanest 30% of each person's windows instead)
  residual       linear+quadratic effect of eye/muscle scores removed from each feature (fitted on training people)
  strict         regress + matched + residual, central/parietal/occipital electrodes only
Features: log band power and between-electrode correlation in 5 bands; logistic regression; held-out people.
"""
import json, sys, warnings, zlib
from fractions import Fraction
import numpy as np, mne
from joblib import Parallel, delayed, dump, load
from scipy import signal, stats
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from eye_check_AI import TUAR, FS, WIN, BANDS, clean_name, features, to_y, new_model
from music_loaders_AI import DS004840_SUSPECT, load_ds002721
from prepare_data_AI import load_stew, load_ds004504
from eye_check_AI import HERE, MUSIC
mne.set_log_level('ERROR'); warnings.filterwarnings('ignore')
OUT = HERE / 'results/artifact_removal'; JOBS = 12; N = int(FS * WIN)
S8 = ['FP1', 'FP2', 'T3', 'T4', 'C3', 'C4', 'O1', 'O2']
S19 = ['FP1', 'FP2', 'F7', 'F3', 'FZ', 'F4', 'F8', 'T3', 'C3', 'CZ', 'C4', 'T4', 'T5', 'P3', 'PZ', 'P4', 'T6', 'O1', 'O2']
S12 = ['FP1', 'FP2', 'F7', 'F3', 'F4', 'F8', 'T3', 'T4', 'T5', 'T6', 'O1', 'O2']          # STEW (AF3/AF4 as FP1/FP2)
SETS = {'S8': S8, 'S19': S19, 'S12': S12}
MAP = {'T7': 'T3', 'T8': 'T4', 'P7': 'T5', 'P8': 'T6', 'AF3': 'FP1', 'AF4': 'FP2'}
BACK = ['C3', 'CZ', 'C4', 'P3', 'PZ', 'P4', 'T5', 'T6', 'O1', 'O2']
nm = lambda c: MAP.get(clean_name(c), clean_name(c))


def filt(x, fs):
    x = np.asarray(x, float); x = x - np.median(x, 1, keepdims=True)
    x = signal.sosfiltfilt(signal.butter(3, [1, 45], 'band', fs=fs, output='sos'), x, axis=1)
    fr = Fraction(FS / fs).limit_denominator(1000)
    return signal.resample_poly(x, fr.numerator, fr.denominator, axis=1) if fs != FS else x


def car(x): return x - x.mean(0)
def scale(x): m = np.median(np.abs(x), 1); return np.median(m[m > 0]) * 1.4826


def tuar(path):
    mne.set_log_level('ERROR')
    r = mne.io.read_raw_edf(path, preload=False); idx = {clean_name(c): c for c in r.ch_names[::-1]}
    x = filt(r.get_data([idx[c] for c in S19]), r.info['sfreq']); out = {}
    for k, S in SETS.items():
        z = car(x[[S19.index(c) for c in S]]); out[k] = features(z / scale(z)).astype(np.float32)
    n = len(out['S8']); eye, mus = np.zeros((2, n))
    for l in open(str(path)[:-4] + '.csv'):
        a = l.strip().split(',')
        if l[0] == '#' or a[0] == 'channel' or len(a) < 4: continue
        s, e = float(a[1]), float(a[2])
        for lab, arr, ok in (('eyem', eye, a[0].startswith('FP')), ('musc', mus, True)):
            if lab in a[3] and ok:
                i = np.arange(int(s // WIN), min(int(e // WIN) + 1, n)); arr[i] = np.maximum(arr[i], np.minimum(e, (i + 1) * WIN) - np.maximum(s, i * WIN))
    return out, eye, mus


def detectors():
    f = OUT / 'detectors.joblib'
    if f.exists(): return load(f)
    R = Parallel(JOBS)(delayed(tuar)(p) for p in sorted(TUAR.rglob('*.edf'))); D = {}
    for k in SETS:
        F = np.concatenate([r[0][k] for r in R])
        for j, n in ((1, 'eye'), (2, 'mus')):
            y = to_y(np.concatenate([r[j] for r in R])); D[k, n] = new_model().fit(F[y >= 0], y[y >= 0])
    dump(D, f); return D


def wfeat(x):
    """(ch, k*N) -> (k, features) scale-free log band power + Fisher-z correlation per band"""
    k = x.shape[1] // N; w = x[:, :k * N].reshape(len(x), k, N).transpose(1, 0, 2)
    f, p = signal.welch(w, FS, nperseg=N)
    bp = np.stack([np.log(p[..., (f >= a) & (f < b)].mean(-1) + 1e-12) for a, b in BANDS], -1).reshape(k, -1)
    bp -= bp.mean(1, keepdims=True); iu = np.triu_indices(len(x), 1); C = []
    for a, b in BANDS:
        z = signal.sosfiltfilt(signal.butter(3, [a, b], 'band', fs=FS, output='sos'), x, axis=1)[:, :k * N].reshape(len(x), k, N).transpose(1, 0, 2)
        z = z - z.mean(-1, keepdims=True); z /= np.linalg.norm(z, axis=-1, keepdims=True) + 1e-12
        C.append(np.arctanh(np.clip(z @ z.transpose(0, 2, 1), -.999, .999))[:, iu[0], iu[1]])
    return np.c_[bp, np.concatenate(C, 1)]


def unit(args):
    """One scale unit (person or session): list of (raw, fs, ch, label, rec_id) -> per-recording window features and scores"""
    recs, S, D, sub, pick = args; x = [filt(r[0], r[1])[[[nm(c) for c in r[2]].index(s) for s in S]] for r in recs]
    if pick is not None:                                   # equal length, middle part
        L = int(min(min(v.shape[1] for v in x), pick * 60 * FS)) // N * N; x = [v[:, (v.shape[1] - L) // 2:][:, :L] for v in x]
    x = [car(v) for v in x]; sc = scale(np.concatenate(x, 1)); x = [v / sc for v in x]
    cat = np.concatenate(x, 1); B = np.linalg.lstsq(cat[:2].T, cat[2:].T, rcond=None)[0].T
    back = [i for i, c in enumerate(S[2:]) if c in BACK]; out = []
    for v, r in zip(x, recs):
        g = car(v[2:] - B @ v[:2]); F = features(v)
        s = np.stack([np.log((p := np.clip(D[n].predict_proba(F)[:, 1], .001, .999)) / (1 - p)) for n in ('eye', 'mus')], 1)
        out.append(dict(all=wfeat(v), noFp=wfeat(car(v[2:])), reg=wfeat(g), back=wfeat(car(g[back])), s=s, y=r[3], sub=sub, rec=r[4]))
    return out


def icu(p):
    mne.set_log_level('ERROR'); r = mne.io.read_raw_edf(p, preload=True)
    i = [[nm(c) for c in r.ch_names].index(s) for s in S8]
    return r.get_data()[i], r.info['sfreq'], S8


def build(task, D):
    if task.startswith('therapy'):
        a, b = task.split('_')[1:]; nf = {'pre': 'preMusicTherapy', 'during': 'musicTherapy', 'post': 'postMusicTherapy'}; U = []
        for d in sorted((MUSIC / 'ds004840').glob('sub-*/ses-*')):
            k = (d.parent.name, d.name)
            if k in DS004840_SUSPECT: continue
            rec = {p: icu(next((d / 'eeg').glob(f'*task-{nf[p]}_eeg.edf'))) for p in nf}
            m = min(v[0].shape[1] / v[1] for v in rec.values()) / 60       # same length for all three phases
            U.append(([(*rec[p], int(p == b), f'{k}_{p}') for p in (a, b)], S8, 'S8', k[0], m))
    else:
        if task == 'ad_cn': R, fs, ch = load_ds004504(HERE.parent / 'data/ds004504', raw=True)[:3]; S = 'S19'
        elif task == 'workload': R, fs, ch = load_stew(next((HERE.parent / 'data/STEW').rglob('sub01_lo.txt')).parent); S = 'S12'
        else: R, fs, ch = load_ds002721(MUSIC / 'ds002721')[:3]; S = 'S19'
        by = {}
        for r in R: by.setdefault(r['subject'], []).append((r['data'], fs, ch, r['label'], r['rec_id']))
        U = [(v, SETS[S], S, s, 5 if task == 'ad_cn' else None) for s, v in by.items()]
    J = [(u[0], u[1], {n: D[u[2], n] for n in ('eye', 'mus')}, u[3], u[4]) for u in U]
    def pick(m): return None if m is None else m
    return Parallel(JOBS)(delayed(unit)(j) for j in J)


def match(u, rng):
    """windows of the two classes inside one unit paired on (eye, muscle); pairs further apart than 0.5 logit are dropped"""
    r = [i for i, d in enumerate(u)]; w = [(i, j) for i in r for j in range(len(u[i]['s']))]
    y = np.array([u[i]['y'] for i, _ in w]); s = np.array([u[i]['s'][j] for i, j in w]); keep = {i: [] for i in r}
    A, B = np.where(y == 0)[0], np.where(y == 1)[0]
    if len(A) > 1500: A = rng.choice(A, 1500, False)
    if len(B) > 1500: B = rng.choice(B, 1500, False)
    c = np.abs(s[A][:, None] - s[B][None]).max(-1); cost = np.where(c <= .5, c, 100.)
    for a, b in zip(*linear_sum_assignment(cost)):
        if c[a, b] <= .5:
            for q in (A[a], B[b]): keep[w[q][0]].append(w[q][1])
    return keep


def table(U, cond, task):
    key = {'none': 'all', 'matched': 'all', 'residual': 'all', 'drop Fp': 'noFp', 'regress': 'reg', 'strict': 'back'}.get(cond); T = []
    for u in U:
        keep = None
        if cond in ('matched', 'strict'):
            if task == 'ad_cn': keep = {i: np.argsort(stats.rankdata(d['s'][:, 0]) + stats.rankdata(d['s'][:, 1]))[:int(.3 * len(d['s']))] for i, d in enumerate(u)}
            else: keep = match(u, np.random.default_rng(zlib.crc32(u[0]['sub'].encode())))
        for i, d in enumerate(u):
            j = np.arange(len(d['s'])) if keep is None else np.array(keep[i], int)
            if len(j) < 3: continue
            T.append((d['s'][j] if cond == 'artifact only' else d[key][j], d['s'][j], d['y'], d['sub'], d['rec'].rsplit('_', 1)[0]))
    return T


def Z(s): return np.c_[np.ones(len(s)), s, s ** 2, s[:, 0] * s[:, 1]]


def evaluate(T, cond, y=None):
    y = np.array([t[2] for t in T]) if y is None else y; g = np.array([t[3] for t in T]); p = np.full(len(y), np.nan)
    if cond == 'artifact only': M = np.array([np.r_[t[0].mean(0), (t[0] > 0).mean(0)] for t in T])
    else: M = np.array([t[0].mean(0) for t in T])
    P = np.array([Z(t[1]).mean(0) for t in T])
    cv = LeaveOneGroupOut() if len(set(g)) < 10 else GroupKFold(10)
    for tr, te in cv.split(M, y, g):
        A, B = M[tr], M[te]
        if cond in ('residual', 'strict'):              # slopes from windows of training people, person means removed
            zz, ff = [], []
            for s in set(g[tr]):
                q = [T[i] for i in tr if g[i] == s]; z = np.concatenate([Z(t[1])[::2] for t in q]); f = np.concatenate([t[0][::2] for t in q]); zz.append(z - z.mean(0)); ff.append(f - f.mean(0))
            zz = np.concatenate(zz); b = np.linalg.solve(zz.T @ zz + 1e-3 * len(zz) * np.eye(zz.shape[1]), zz.T @ np.concatenate(ff)); A, B = A - P[tr] @ b, B - P[te] @ b
        p[te] = make_pipeline(StandardScaler(), LogisticRegression(C=.01 if cond != 'artifact only' else 1, class_weight='balanced', max_iter=500)).fit(A, y[tr]).predict_proba(B)[:, 1]
    return y, p, g


def run(U, cond, task, nperm):
    T = table(U, cond, task)
    if len(T) < 10 or len({t[2] for t in T}) < 2: return dict(task=task, condition=cond, note=f'too few recordings left ({len(T)})')
    y, p, g = evaluate(T, cond); rng = np.random.default_rng(0); us = np.unique(g); bs = []
    for _ in range(1000):
        i = np.concatenate([np.where(g == s)[0] for s in rng.choice(us, len(us))])
        if len(set(y[i])) == 2: bs.append(balanced_accuracy_score(y[i], p[i] > .5))
    ba = balanced_accuracy_score(y, p > .5); null = []
    unit_ids = np.array([t[4] for t in T]) if task.startswith('therapy') else g
    for _ in range(nperm):
        if task == 'ad_cn': yy = rng.permutation(y)
        elif task == 'rest_music':
            yy = y.copy()
            for s in us: yy[g == s] = rng.permutation(y[g == s])
        else:
            fl = {s: rng.random() < .5 for s in set(unit_ids)}; yy = np.array([1 - v if fl[s] else v for v, s in zip(y, unit_ids)])
        null.append(balanced_accuracy_score(yy, evaluate(T, cond, yy)[1] > .5))
    a = [np.concatenate([t[1] for t in T if t[2] == c]).mean(0) for c in (0, 1)]
    return dict(task=task, condition=cond, bal_acc=ba, ci=[float(v) for v in np.quantile(bs, [.025, .975])], auc=roc_auc_score(y, p), p=(1 + sum(n >= ba - 1e-9 for n in null)) / (nperm + 1) if nperm else None,
                people=len(us), recordings=len(y), windows=int(sum(len(t[1]) for t in T)), eye_gap=float(a[1][0] - a[0][0]), muscle_gap=float(a[1][1] - a[0][1]))


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True); D = detectors(); print('detectors ready', flush=True); res = []
    C = ['artifact only', 'none', 'drop Fp', 'regress', 'matched', 'residual', 'strict']
    for task in (sys.argv[1:] or ['therapy_pre_during', 'therapy_during_post', 'therapy_pre_post', 'workload', 'ad_cn', 'rest_music']):
        U = build(task, D)
        for r in Parallel(7)(delayed(run)(U, c, task, 200 if task != 'rest_music' else 50) for c in C):
            res.append(r); print({k: (round(v, 3) if isinstance(v, float) else [round(x, 2) for x in v] if isinstance(v, list) else v) for k, v in r.items()}, flush=True)
        json.dump(res, open(OUT / f'summary{"_" + "_".join(sys.argv[1:]) if sys.argv[1:] else ""}.json', 'w'), indent=1, default=float)
    print('DONE')
