"""Write prepared/*.pkl for training EEGminer itself with and without matched eye/muscle activity (see artifact_removal_AI.py).
rand = random 2 s windows, match = same number of windows with matched eye+muscle scores, regmatch = matched + forehead regressed out.
Train with --window-sec 2 so that evaluation windows never cross a join."""
import zlib
import numpy as np
from artifact_removal_AI import S8, S12, N, detectors, build, match, filt, car, nm
import artifact_removal_AI as A
from eeg_data_AI import save_prepared
from eye_check_AI import HERE

old = A.wfeat
A.wfeat = lambda x: np.stack([x[:, i * N:(i + 1) * N] for i in range(x.shape[1] // N)]).astype(np.float32)   # keep signals instead of features

if __name__ == '__main__':
    A.JOBS = 1
    D = detectors()
    for task, S, cl in (('therapy_pre_during', S8, ['pre', 'during']), ('therapy_during_post', S8, ['during', 'post']), ('workload', S12, ['rest', 'workload'])):
        U = build(task, D); rng = np.random.default_rng(0); R = {k: [] for k in ('rand', 'match', 'regmatch')}
        for u in U:
            keep = match(u, np.random.default_rng(zlib.crc32(u[0]['sub'].encode())))
            if min(len(v) for v in keep.values()) < 8: print('dropped', u[0]['sub'], [len(v) for v in keep.values()]); continue
            for i, d in enumerate(u):
                j = np.sort(keep[i]).astype(int); q = np.sort(rng.choice(len(d['s']), len(j), False)); c = lambda w: np.concatenate(list(w), 1)
                for k, w in (('rand', d['all'][q]), ('match', d['all'][j]), ('regmatch', d['reg'][j])): R[k].append((c(w), d['y'], d['sub'], d['rec']))
        for k, r in R.items():
            ch = S if k != 'regmatch' else S[2:]
            save_prepared(HERE / f'prepared/{task}_ac{k}.pkl', dict(data=[a[0] for a in r], label=np.array([a[1] for a in r]), subject=np.array([a[2] for a in r]), rec_id=[a[3] for a in r],
                fs=128., ch_names=list(ch), task=task, classes=cl, meta=dict(source='artifact_control', condition=k, artifact='none', band=[1, 45])))
            print(task, k, len(r), 'recordings', len({a[2] for a in r}), 'people', r[0][0].shape)
