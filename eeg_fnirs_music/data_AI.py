"""Loader for the EEG + fNIRS + PPG music-emotion dataset in EEGminer/open_access.

Layout (checked 2026-12-15):
  open_access/sub_1_20|sub_21_44/{eeg,fnirs,ppg}/sub_<k>/block<b>_trial<t>.npy  (40 trials of 60 s)
  open_access/sub_*/eeg/sub_<k>/label.csv  rows music_label (HAHV/HALV/LAHV/LALV), score_v/a/l (1-9)
  eeg   (2, 15000)   250 Hz, 2 channels (forehead)
  fnirs (24, 1500)   25 Hz, 8 optode channels x (HbO, HbR, HbT); HbT = HbO + HbR exactly.
                     Channels 4 and 8 (index 3, 7) are short-separation (0.795 cm) -> scalp signal.
  ppg   (16, 1500)   25 Hz raw optical intensity of the same optodes (2 wavelengths x 8); cardiac pulse.
sub_21, sub_28, sub_43 have only 20 trials.
"""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent / 'open_access'
FS_EEG, FS_FNIRS = 250., 25.
SHORT = (3, 7)                          # short-separation fNIRS channels
LONG = (0, 1, 2, 4, 5, 6)               # brain-sensitive fNIRS channels
SIDE = {0: 3, 1: 3, 2: 3, 4: 7, 5: 7, 6: 7}   # long channel -> short channel on the same side (by distance list order)


def _labels(f):
    # Two formats exist: 'index,Unnamed: 0,block..' (name in col 0) and ',index,block..' (name in col 1,
    # sub_21/28/43). The row name is whichever of the first two cells is not a number.
    rows = list(csv.reader(open(f)))
    head = rows[0][2:]
    out = {}
    for r in rows[1:]:
        name = r[0] if not r[0].lstrip('-').isdigit() else r[1]
        out[name] = dict(zip(head, r[2:]))
    return out


def load(root=ROOT, modalities=('eeg', 'fnirs', 'ppg')):
    """Return list of dicts: subject, trial, category, valence, arousal, liking, and one array per modality.
    fnirs is returned as (8, 2, T): channel x (HbO, HbR)."""
    root = Path(root)
    recs = []
    for sdir in sorted(root.glob('sub_*/eeg/sub_*'), key=lambda p: int(p.name.split('_')[1])):
        sub = sdir.name
        lab = _labels(sdir / 'label.csv')
        for f in sorted(sdir.glob('block*_trial*.npy')):
            t = f.stem
            r = dict(subject=sub, trial=t, category=lab['music_label'][t],
                     valence=float(lab['score_v'][t]), arousal=float(lab['score_a'][t]),
                     liking=float(lab['score_l'][t]))
            for m in modalities:
                x = np.load(sdir.parent.parent / m / sub / f.name)
                if m == 'fnirs':
                    x = x.reshape(8, 3, -1)[:, :2]
                r[m] = x
            recs.append(r)
    return recs


def target(recs, task):
    """Binary labels (NaN = trial dropped) for a task name.
    valence_cat / arousal_cat: from the music category (HV vs LV, HA vs LA).
    valence_self / liking_self: own rating >= 6 -> 1, <= 4 -> 0, 5 dropped."""
    if task == 'valence_cat':
        return np.array([float(r['category'].endswith('HV')) for r in recs])
    if task == 'arousal_cat':
        return np.array([float(r['category'].startswith('HA')) for r in recs])
    key = {'valence_self': 'valence', 'arousal_self': 'arousal', 'liking_self': 'liking'}[task]
    v = np.array([r[key] for r in recs])
    return np.where(v >= 6, 1., np.where(v <= 4, 0., np.nan))
