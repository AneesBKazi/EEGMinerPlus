"""Crossed-time test: is 'rest vs music' about music or about recording time?

First half: rest comes BEFORE music. Second half: rest comes AFTER music. Models are trained on one half and tested on the
other half of people not seen in training. A model that uses slow drift learns the wrong direction and falls below 50%;
a model that detects music (or anything else that changes only with music) stays above 50%.
  ds002721  first half = resting run 1 vs music run 2, second half = music run 5 vs resting run 6
  therapy   first half = before vs during, second half = during vs after (one recording per phase and session)
p-values: sign-flip test over people on (accuracy - 50%), two-sided.

Run:  python music_time_AI.py   -> results/music_audit/crossed_time.json
"""
import json, re
import numpy as np
from joblib import Parallel, delayed
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import artifact_removal_AI as A
import music_audit_AI as M


def half_tables(H, cond, task):
    return [A.table(U, cond, task) for U in H]


def design(T, cond):
    if cond == 'artifact only':
        X = np.array([np.r_[t[0].mean(0), (t[0] > 0).mean(0)] for t in T])
    else:
        X = np.array([t[0].mean(0) for t in T])
    return X, np.array([t[2] for t in T]), np.array([t[3] for t in T]), np.array([A.Z(t[1]).mean(0) for t in T])


def slopes(T, people):
    """Artifact effect on every feature from training people (as in artifact_removal_AI.evaluate)."""
    zz, ff = [], []
    for s in people:
        q = [t for t in T if t[3] == s]
        z = np.concatenate([A.Z(t[1])[::2] for t in q])
        f = np.concatenate([t[0][::2] for t in q])
        zz.append(z - z.mean(0))
        ff.append(f - f.mean(0))
    zz = np.concatenate(zz)
    return np.linalg.solve(zz.T @ zz + 1e-3 * len(zz) * np.eye(zz.shape[1]), zz.T @ np.concatenate(ff))


def predict(T1, T2, cond):
    """Train on T1, test on T2, people held out. Returns accuracy per person."""
    X1, y1, g1, P1 = design(T1, cond)
    X2, y2, g2, P2 = design(T2, cond)
    people = np.array(sorted(set(g1) & set(g2)))
    cv = LeaveOneGroupOut() if len(people) < 10 else GroupKFold(10)
    acc = {}
    for tr, te in cv.split(people, groups=people):
        a, b = np.isin(g1, people[tr]), np.isin(g2, people[te])
        XA, XB = X1[a], X2[b]
        if cond == 'strict':
            w = slopes(T1, people[tr])
            XA, XB = XA - P1[a] @ w, XB - P2[b] @ w
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1 if cond == 'artifact only' else .01, class_weight='balanced', max_iter=500))
        p = m.fit(XA, y1[a]).predict(XB)
        for s in people[te]:
            k = g2[b] == s
            if len(set(y2[b][k])) == 2:
                acc[s] = balanced_accuracy_score(y2[b][k], p[k])
    return acc


def summary(name, cond, kind, accs):
    s = sorted(set.intersection(*[set(a) for a in accs]))
    v = np.array([np.mean([a[i] for a in accs]) for i in s])
    rng = np.random.default_rng(0)
    bs = [rng.choice(v, len(v)).mean() for _ in range(2000)]
    d = v - .5
    null = (rng.choice([-1, 1], (5000, len(d))) * d).mean(1)
    r = dict(task=name, condition=cond, test=kind, bal_acc=v.mean(), ci=list(np.quantile(bs, [.025, .975])),
             p=(1 + (np.abs(null) >= abs(d.mean()) - 1e-12).sum()) / 5001, people=len(s), people_above=int((d > 0).sum()), people_below=int((d < 0).sum()))
    print(f"{name:10s} {cond:14s} {kind:12s} {100 * r['bal_acc']:5.1f} [{100 * r['ci'][0]:.0f}, {100 * r['ci'][1]:.0f}] p {r['p']:.3f} "
          f"people {r['people']} above/below {r['people_above']}/{r['people_below']}", flush=True)
    return r


if __name__ == '__main__':
    D = M.detectors()
    res = []
    U = M.build('ds002721', D)
    H1 = M.relabel(U, lambda r, y: {1: 0, 2: 1}.get(r))
    H2 = M.relabel(U, lambda r, y: {6: 0, 5: 1}.get(r))
    data = [('ds002721', H1, H2, 'rest_music')]
    D8 = A.detectors()
    T1, T2 = A.build('therapy_pre_during', D8), A.build('therapy_during_post', D8)
    for u in T2:                                         # label 1 = during in both halves
        for d in u:
            d['y'] = 1 - d['y']
    data.append(('therapy', T1, T2, 'therapy_x'))
    for name, a, b, task in data:
        for cond in ('artifact only', 'none', 'regress', 'matched', 'strict'):
            Ta, Tb = half_tables((a, b), cond, task)
            same = Parallel(2)(delayed(predict)(x, x, cond) for x in (Ta, Tb))
            cross = Parallel(2)(delayed(predict)(x, y, cond) for x, y in ((Ta, Tb), (Tb, Ta)))
            res += [summary(name, cond, 'same half', same), summary(name, cond, 'crossed', cross)]
    json.dump(res, open(M.OUT / 'crossed_time.json', 'w'), indent=1, default=float)
    print('DONE')
