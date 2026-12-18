"""Music-only audit: artifact_removal_AI.py applied to every music EEG dataset, plus a recording-time control.

Tasks (therapy contrasts and ds002721 rest/music are already in results/artifact_removal/summary.json)
  rest_music_physionet   rest vs music, 20 people, 4 electrodes
  valence_met            negative vs positive music, 20 people
  enjoyment_musing       less vs more enjoyed song, 20 people (eyes closed)
  familiarity            unfamiliar vs familiar song, 22 people (already ICA-cleaned by its authors)
Time controls on ds002721 (no music difference between the classes, so accuracy should be 50%)
  ctrl_rest_first_last   first vs last resting run
  ctrl_music_early_late  first vs last music run
  rest_first_music, rest_last_music   the real contrast against each resting run separately
Permutations shuffle labels within person. Window features, matching and models are those of artifact_removal_AI.py.

Run:  python music_audit_AI.py [task ...]   -> results/music_audit/<task>.json
"""
import json, re, sys
import numpy as np
from joblib import Parallel, delayed, dump, load
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
import artifact_removal_AI as A
from artifact_removal_AI import BACK, N, S19, car, filt, nm, run, scale, wfeat
from eye_check_AI import HERE, MUSIC, TUAR, features, new_model, to_y
from music_loaders_AI import load_music

OUT = HERE / 'results/music_audit'
JOBS = 12
S4 = ['F8', 'T3', 'CZ', 'P4']                        # PhysioNet: T7 F8 Cz P4, F8 is closest to the eyes
A.SETS['S4'] = S4
EGI = dict(E22='FP1', E9='FP2', E33='F7', E24='F3', E11='FZ', E124='F4', E122='F8', E45='T3', E36='C3', E129='CZ', E104='C4',
           E108='T4', E58='T5', E52='P3', E62='PZ', E92='P4', E96='T6', E70='O1', E83='O2')   # HydroCel-128 10-20 equivalents
COND = ['artifact only', 'none', 'drop Fp', 'regress', 'matched', 'residual', 'strict']


def detectors():
    """Detectors for the 19- and 4-electrode layouts, with held-out-patient AUC for every layout."""
    f = OUT / 'detectors.joblib'
    if f.exists():
        return load(f)
    P = sorted(TUAR.rglob('*.edf'))
    R = Parallel(JOBS)(delayed(tuar_sets)(p) for p in P)
    pat = np.concatenate([[p.name.split('_')[0]] * len(r[1]) for p, r in zip(P, R)])
    D, rep = {}, []
    for k in A.SETS:
        F = np.concatenate([r[0][k] for r in R])
        for j, n in ((1, 'eye'), (2, 'mus')):
            y = to_y(np.concatenate([r[j] for r in R]))
            ok = y >= 0
            Fo, yo, go, s = F[ok], y[ok], pat[ok], np.zeros(ok.sum())
            for tr, te in GroupKFold(5).split(Fo, yo, go):
                s[te] = new_model().fit(Fo[tr], yo[tr]).predict_proba(Fo[te])[:, 1]
            rep.append(dict(layout=k, electrodes=len(A.SETS[k]), detector=n, auc=round(roc_auc_score(yo, s), 3)))
            print(rep[-1], flush=True)
            D[k, n] = new_model().fit(Fo, yo)
    json.dump(rep, open(OUT / 'detectors.json', 'w'), indent=1)
    dump(D, f)
    return D


def tuar_sets(p):
    A.SETS['S4'] = S4                                # make sure worker processes know the extra layout
    return A.tuar(p)


def unit(recs, S, D, sub, nf):
    """All recordings of one person -> window features and eye/muscle scores (nf = number of forehead channels)."""
    x = []
    for r in recs:
        names = [EGI.get(c.upper(), nm(c)) for c in r['ch']]
        x.append(car(filt(np.asarray(r['data'])[[names.index(s) for s in S]], r['fs'])))
    cat = np.concatenate(x, 1)
    sc = scale(cat)
    B = np.linalg.lstsq(cat[:nf].T, cat[nf:].T, rcond=None)[0].T
    back = [i for i, c in enumerate(S[nf:]) if c in BACK or len(S) == 4]
    out = []
    for v, r in zip(x, recs):
        v = v / sc
        g = car(v[nf:] - B @ v[:nf])
        F = features(v)
        s = []
        for n in ('eye', 'mus'):
            p = np.clip(D[n].predict_proba(F)[:, 1], .001, .999)
            s.append(np.log(p / (1 - p)))
        out.append(dict(all=wfeat(v), noFp=wfeat(car(v[nf:])), reg=wfeat(g), back=wfeat(car(g[back])), s=np.stack(s, 1),
                        y=r['label'], sub=sub, rec=r['rec_id']))
    return out


SRC = dict(rest_music_physionet=('physionet_auditory', 'S4', 1), valence_met=('ds008701', 'S19', 2),
           enjoyment_musing=('ds003774', 'S19', 2), familiarity=('zenodo_interoception', 'S19', 2), ds002721=('ds002721', 'S19', 2))


def build(src, D):
    name, S, nf = SRC[src]
    recs, fs, ch = load_music(name, MUSIC / name)[:3]
    by = {}
    for r in recs:
        by.setdefault(r['subject'], []).append(dict(r, fs=fs, ch=list(ch)))
    print(src, len(recs), 'recordings', len(by), 'people', fs, 'Hz', flush=True)
    d = {n: D[S, n] for n in ('eye', 'mus')}
    return Parallel(JOBS)(delayed(unit)(v, A.SETS[S], d, s, nf) for s, v in by.items())


def relabel(U, f):
    """New labels from the run number; recordings with f(run, label) = None are dropped."""
    V = []
    for u in U:
        w = []
        for d in u:
            y = f(int(re.search(r'run(\d)', d['rec']).group(1)), d['y'])
            if y is not None:
                w.append(dict(d, y=y))
        if len({d['y'] for d in w}) == 2:
            V.append(w)
    return V


TIME = dict(ctrl_rest_first_last=lambda r, y: {1: 0, 6: 1}.get(r),
            ctrl_music_early_late=lambda r, y: {2: 0, 5: 1}.get(r),
            rest_first_music=lambda r, y: 1 if 2 <= r <= 5 else (0 if r == 1 else None),
            rest_last_music=lambda r, y: 1 if 2 <= r <= 5 else (0 if r == 6 else None))


def report(U, task, conds, nperm=50):
    res = Parallel(7)(delayed(run)(U, c, 'rest_music', nperm) for c in conds)
    for r in res:
        r['task'] = task
        if 'bal_acc' in r:
            print(f"{task:24s} {r['condition']:14s} {100 * r['bal_acc']:5.1f} [{100 * r['ci'][0]:.0f}, {100 * r['ci'][1]:.0f}] AUC {r['auc']:.2f} "
                  f"p {r['p']:.3f} people {r['people']} recs {r['recordings']} gaps eye {r['eye_gap']:+.2f} muscle {r['muscle_gap']:+.2f}", flush=True)
        else:
            print(task, r, flush=True)
    json.dump(res, open(OUT / f'{task}.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    D = detectors()
    todo = sys.argv[1:] or list(SRC)
    for src in todo:
        U = build(src, D)
        if src == 'ds002721':
            for t, f in TIME.items():
                report(relabel(U, f), t, ['artifact only', 'none', 'matched', 'strict'])
        else:
            report(U, src, COND)
    print('DONE', flush=True)
