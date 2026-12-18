"""Control for artifact_removal_AI.py: is the drop after matching just due to fewer windows?
Keeps the SAME number of windows per recording as 'matched', chosen at random (20 repeats)."""
import json, sys, zlib
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from artifact_removal_AI import OUT, build, detectors, evaluate, match


def once(U, key, seed, matched):
    rng = np.random.default_rng(seed); T = []
    for u in U:
        keep = match(u, np.random.default_rng(seed + zlib.crc32(u[0]['sub'].encode())))
        for i, d in enumerate(u):
            j = np.array(keep[i], int)
            if len(j) < 3: continue
            if not matched: j = rng.choice(len(d['s']), len(j), False)
            T.append((d[key][j], d['s'][j], d['y'], d['sub'], d['rec']))
    y, p, _ = evaluate(T, 'none'); return balanced_accuracy_score(y, p > .5), roc_auc_score(y, p), min(len(t[1]) for t in T)


D = detectors(); res = []
for task in ('therapy_pre_during', 'therapy_during_post', 'therapy_pre_post', 'workload'):
    U = build(task, D)
    for key in ('all', 'reg'):
        for m in (False, True):
            v = np.array(Parallel(10)(delayed(once)(U, key, s, m) for s in range(20)))
            r = dict(task=task, features=key, windows='matched' if m else 'random same number', bal_acc=v[:, 0].mean(), sd=v[:, 0].std(), auc=v[:, 1].mean(), fewest_windows=int(v[:, 2].min())); res.append(r)
            print({k: round(x, 3) if isinstance(x, float) else x for k, x in r.items()}, flush=True)
json.dump(res, open(OUT / 'control.json', 'w'), indent=1, default=float)
