"""Load a raw EEG dataset, preprocess it as in the EEGminer paper (sec. 4.1) and save a
prepared dataset for train_AI.py / svm_baseline_AI.py.

Preprocessing, per recording, in the paper's order:
  1. zero-phase band-pass, 3rd-order Butterworth (1-45 Hz; SEED 0.5-99.5 Hz)
  2. artifact suppression with wavelet-enhanced ICA (wICA), per trial
  3. common average reference
  4. resample to 128 Hz (the EEGminer models assume fs = 128)
Per-input standardization is done later, on each window, by the training script.

The paper's wICA is an unpublished in-house EEGLAB implementation. The version here follows
the same recipe (ICA -> biorthogonal wavelet decomposition of each IC -> hard threshold chosen by
false discovery rate -> subtract the artifact part -> reconstruct) using scikit-learn FastICA and
PyWavelets, so results will be close but not identical. Use --artifact none to skip it.

Supported sources
  stew   STEW folder with subXX_lo.txt (rest, label 0) and subXX_hi.txt (workload, label 1)
  seed   SEED folder 'Preprocessed_EEG' with <subject>_<date>.mat files and label.mat.
         Neutral clips are dropped; negative = 0, positive = 1.
  npz    Generic .npz (use this for MyBrainTunes or your own data) with keys
           X        (n, channels, time) array, or object array of (channels, time) arrays
           y        (n,) binary labels 0/1
           subject  (n,) subject ids
           fs       sampling rate
         optional: ch_names (channels,), rec_id (n,), classes (2,)
  ds004504  OpenNeuro ds004504 folder (Alzheimer's / FTD / healthy, 19 ch, 500 Hz). Pick two groups
         with --groups (default A C = AD vs CN). Uses the authors' cleaned derivatives/ and skips wICA.

Examples
  python prepare_data_AI.py stew /path/to/STEW --out prepared/stew.pkl
  python prepare_data_AI.py seed /path/to/SEED/Preprocessed_EEG --out prepared/seed.pkl --jobs 16
  python prepare_data_AI.py npz mybraintunes_female_male.npz --task female_male --out prepared/fm.pkl
  python prepare_data_AI.py ds004504 /path/to/ds004504 --groups A C --out prepared/ad_cn.pkl --jobs 8
"""

import argparse
import re
import time
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy import io as sio
from scipy import signal
from scipy.stats import norm

from eeg_data_AI import save_prepared
from music_loaders_AI import MUSIC_SOURCES, PRECLEANED, load_music

EMOTIV_CH = ['AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1', 'O2', 'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4']
SEED_CH = ['FP1', 'FPZ', 'FP2', 'AF3', 'AF4', 'F7', 'F5', 'F3', 'F1', 'FZ', 'F2', 'F4', 'F6', 'F8',
           'FT7', 'FC5', 'FC3', 'FC1', 'FCZ', 'FC2', 'FC4', 'FC6', 'FT8', 'T7', 'C5', 'C3', 'C1',
           'CZ', 'C2', 'C4', 'C6', 'T8', 'TP7', 'CP5', 'CP3', 'CP1', 'CPZ', 'CP2', 'CP4', 'CP6',
           'TP8', 'P7', 'P5', 'P3', 'P1', 'PZ', 'P2', 'P4', 'P6', 'P8', 'PO7', 'PO5', 'PO3', 'POZ',
           'PO4', 'PO6', 'PO8', 'CB1', 'O1', 'OZ', 'O2', 'CB2']
# SEED film-clip emotion labels for the 15 clips (1 positive, 0 neutral, -1 negative);
# overridden by label.mat when present.
SEED_CLIP_LABELS = [1, 0, -1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 0, 1, -1]

DEFAULTS = {  # source -> (band, task, classes)
    'stew': ((1., 45.), 'workload', ['rest', 'workload']),
    'seed': ((0.5, 99.5), 'emotion', ['negative', 'positive']),
    'npz': ((1., 45.), None, None),
    'ds004504': ((1., 45.), None, None),  # task/classes come from --groups
}
DEFAULTS.update({s: ((1., 45.), None, None) for s in MUSIC_SOURCES})  # music datasets
# OpenNeuro ds004504 group codes (participants.tsv "Group" column)
DS004504_GROUPS = {'A': 'AD', 'F': 'FTD', 'C': 'CN'}


# ----------------------------------------------------------------------------- loaders

def load_stew(root):
    root = Path(root)
    files = sorted(root.glob('sub*_lo.txt')) + sorted(root.glob('sub*_hi.txt'))
    if not files:
        raise FileNotFoundError(f'No subXX_lo.txt / subXX_hi.txt files in {root}')
    recs = []
    for f in files:
        m = re.match(r'sub(\d+)_(lo|hi)\.txt$', f.name)
        if m is None:
            continue
        x = np.loadtxt(f, dtype=np.float64).T  # file is (time, 14)
        if x.shape[0] != 14:
            raise ValueError(f'{f}: expected 14 channels, got shape {x.shape}')
        recs.append(dict(data=x, label=int(m.group(2) == 'hi'), subject=f'sub{int(m.group(1)):02d}',
                         rec_id=f.stem))
    return recs, 128., EMOTIV_CH


def load_seed(root):
    root = Path(root)
    clip_labels = SEED_CLIP_LABELS
    if (root / 'label.mat').exists():
        clip_labels = sio.loadmat(root / 'label.mat')['label'].reshape(-1).astype(int).tolist()
    files = sorted(f for f in root.glob('*.mat') if f.name != 'label.mat')
    if not files:
        raise FileNotFoundError(f'No SEED .mat files in {root}')
    recs = []
    for f in files:
        subject = f.stem.split('_')[0]
        mat = sio.loadmat(f)
        for key, value in mat.items():
            m = re.match(r'.*_eeg(\d+)$', key)
            if m is None:
                continue
            clip = int(m.group(1))
            lab = clip_labels[clip - 1]
            if lab == 0:  # drop neutral clips (positive vs negative task)
                continue
            recs.append(dict(data=np.asarray(value, dtype=np.float64), label=int(lab > 0),
                             subject=f'S{int(subject):02d}', rec_id=f'{f.stem}_clip{clip:02d}'))
    return recs, 200., SEED_CH


def load_npz(path):
    z = np.load(path, allow_pickle=True)
    X, y, subj, fs = z['X'], z['y'], z['subject'], float(z['fs'])
    n = len(y)
    rec_ids = z['rec_id'].astype(str).tolist() if 'rec_id' in z else [f'rec{i:06d}' for i in range(n)]
    recs = [dict(data=np.asarray(X[i], dtype=np.float64), label=int(y[i]), subject=str(subj[i]),
                 rec_id=rec_ids[i]) for i in range(n)]
    ch = z['ch_names'].astype(str).tolist() if 'ch_names' in z else [f'ch{i}' for i in range(recs[0]['data'].shape[0])]
    classes = z['classes'].astype(str).tolist() if 'classes' in z else None
    if set(np.unique(y)) - {0, 1}:
        raise ValueError('y must contain binary labels 0/1')
    return recs, fs, ch, classes


def load_ds004504(root, groups=('A', 'C'), raw=False):
    """OpenNeuro ds004504: resting-state eyes-closed EEG, AD / FTD / healthy (CN), 19 ch, 500 Hz.

    One recording per subject. groups = (positive group, negative group), e.g. ('A', 'C') gives
    label 1 = AD, label 0 = CN. By default the authors' cleaned recordings in derivatives/
    (0.5-45 Hz, A1-A2 reference, ASR + ICA artifact removal) are used; raw=True uses the raw ones.
    """
    import mne
    root = Path(root)
    pos, neg = groups
    rows = [line.rstrip('\n').split('\t') for line in open(root / 'participants.tsv')]
    head, rows = rows[0], rows[1:]
    i_id, i_grp = head.index('participant_id'), head.index('Group')
    base = root if raw else root / 'derivatives'
    recs, fs, ch = [], None, None
    for r in rows:
        sid, grp = r[i_id], r[i_grp]
        if grp not in (pos, neg):
            continue
        f = base / sid / 'eeg' / f'{sid}_task-eyesclosed_eeg.set'
        rec = mne.io.read_raw_eeglab(f, preload=True, verbose='error')
        if fs is None:
            fs, ch = float(rec.info['sfreq']), list(rec.ch_names)
        if float(rec.info['sfreq']) != fs or list(rec.ch_names) != ch:
            raise ValueError(f'{f}: sampling rate or channel order differs from the first recording')
        x = rec.get_data() * 1e6  # volts -> microvolts
        recs.append(dict(data=x.astype(np.float32), label=int(grp == pos), subject=sid, rec_id=sid))
    if not recs:
        raise FileNotFoundError(f'No recordings for groups {groups} in {base}')
    classes = [DS004504_GROUPS[neg], DS004504_GROUPS[pos]]
    task = f'{DS004504_GROUPS[pos]}_{DS004504_GROUPS[neg]}'.lower()  # e.g. ad_cn
    return recs, fs, ch, classes, task


# ----------------------------------------------------------------------------- preprocessing

def bandpass(x, fs, low, high, order=3):
    nyq = fs / 2
    high = min(high, 0.99 * nyq)
    sos = signal.butter(order, [low / nyq, high / nyq], btype='bandpass', output='sos')
    return signal.sosfiltfilt(sos, x, axis=-1)


def _fdr_threshold(d, sigma, q):
    """Abramovich & Benjamini (1996) FDR threshold for wavelet coefficients d."""
    if sigma <= 0:
        return np.inf
    p = 2 * (1 - norm.cdf(np.abs(d) / sigma))
    p_sorted = np.sort(p)
    m = len(p_sorted)
    below = np.where(p_sorted <= q * np.arange(1, m + 1) / m)[0]
    if len(below) == 0:
        return np.inf  # no significant (artifact) coefficients
    p_k = p_sorted[below[-1]]
    return sigma * norm.ppf(1 - p_k / 2)


def wica(x, fs, wavelet='bior4.4', q=0.05, seed=0):
    """Wavelet-enhanced ICA (Castellanos & Makarov 2006). x: (channels, time) -> cleaned x.
    Large wavelet coefficients of each independent component (selected by an FDR hard threshold)
    are treated as artifact and subtracted from the component."""
    import pywt
    from sklearn.decomposition import FastICA
    n_ch, n_t = x.shape
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ica = FastICA(n_components=n_ch, whiten='unit-variance', max_iter=1000, tol=1e-4,
                      random_state=seed)
        sources = ica.fit_transform(x.T)  # (time, components)
    # Decompose down to ~0.5 Hz so the approximation band holds only slow drifts/artifacts.
    level = int(np.ceil(np.log2(fs)))
    level = max(1, min(level, pywt.dwt_max_level(n_t, pywt.Wavelet(wavelet).dec_len)))
    clean = np.empty_like(sources)
    for k in range(sources.shape[1]):
        s = sources[:, k]
        coeffs = pywt.wavedec(s, wavelet, level=level)
        artifact = []
        for c in coeffs:
            # Level-dependent noise estimate: ongoing rhythms are dense within their scale and raise
            # the median, so only transient (sparse, large) events exceed the FDR threshold.
            sigma = np.median(np.abs(c)) / 0.6745
            thr = _fdr_threshold(c, sigma, q)
            artifact.append(np.where(np.abs(c) >= thr, c, 0.))
        clean[:, k] = s - pywt.waverec(artifact, wavelet)[:n_t]
    return ica.inverse_transform(clean).T


def preprocess_one(x, fs, band, artifact, target_fs):
    x = bandpass(x, fs, *band)
    if artifact == 'wica':
        x = wica(x, fs)
    x = x - x.mean(axis=0, keepdims=True)  # common average reference
    if target_fs != fs:
        frac = Fraction(target_fs / fs).limit_denominator(1000)
        x = signal.resample_poly(x, frac.numerator, frac.denominator, axis=-1)
    return x.astype(np.float32)


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('source', choices=['stew', 'seed', 'npz', 'ds004504'] + MUSIC_SOURCES)
    ap.add_argument('--contrast', nargs=2, choices=['pre', 'during', 'post'],
                    help='ds004840 only: two therapy phases, label 0 then label 1 (default pre during)')
    ap.add_argument('path', help='dataset folder (stew/seed/ds004504) or .npz file')
    ap.add_argument('--groups', nargs=2, default=['A', 'C'], choices=list(DS004504_GROUPS),
                    help='ds004504 only: positive and negative group, A=AD F=FTD C=CN (default A C)')
    ap.add_argument('--raw', action='store_true',
                    help='ds004504 only: use raw recordings instead of the cleaned derivatives/')
    ap.add_argument('--out', required=True, help='output .pkl path')
    ap.add_argument('--task', help='task name for training presets: music_rest, female_male, '
                                   'emotion, workload (default from source)')
    ap.add_argument('--classes', nargs=2, help='names of class 0 and class 1')
    ap.add_argument('--band', nargs=2, type=float, help='band-pass limits in Hz (default per source)')
    ap.add_argument('--artifact', choices=['wica', 'none'],
                    help='default wica; none for ds004504 derivatives, which are already ICA-cleaned')
    ap.add_argument('--target-fs', type=float, default=128.)
    ap.add_argument('--jobs', type=int, default=1, help='parallel workers for preprocessing')
    args = ap.parse_args()

    band, task, classes = DEFAULTS[args.source]
    if args.source == 'stew':
        recs, fs, ch = load_stew(args.path)
    elif args.source == 'seed':
        recs, fs, ch = load_seed(args.path)
    elif args.source == 'ds004504':
        recs, fs, ch, classes, task = load_ds004504(args.path, args.groups, args.raw)
    elif args.source in MUSIC_SOURCES:
        recs, fs, ch, classes, task = load_music(args.source, args.path, args.contrast)
    else:
        recs, fs, ch, classes = load_npz(args.path)
    if args.artifact is None:
        args.artifact = 'none' if ((args.source == 'ds004504' and not args.raw)
                                   or args.source in PRECLEANED) else 'wica'
    band = tuple(args.band) if args.band else band
    task = args.task or task
    classes = args.classes or classes or ['class0', 'class1']
    if task is None:
        ap.error('--task is required for npz input')

    print(f'Loaded {len(recs)} recordings from {len(set(r["subject"] for r in recs))} subjects, '
          f'{len(ch)} channels, {fs:g} Hz. Preprocessing: band {band[0]:g}-{band[1]:g} Hz, '
          f'artifact={args.artifact}, CAR, resample to {args.target_fs:g} Hz, jobs={args.jobs}')
    t0 = time.time()
    data = Parallel(n_jobs=args.jobs, verbose=5 if args.jobs > 1 else 0)(
        delayed(preprocess_one)(r['data'], fs, band, args.artifact, args.target_fs) for r in recs)
    print(f'Preprocessing took {time.time() - t0:.0f} s')

    ds = dict(data=data,
              label=np.array([r['label'] for r in recs]),
              subject=np.array([r['subject'] for r in recs]),
              rec_id=[r['rec_id'] for r in recs],
              fs=float(args.target_fs), ch_names=list(ch), task=task, classes=list(classes),
              meta=dict(source=args.source, path=str(Path(args.path).resolve()), original_fs=fs,
                        band=list(band), artifact=args.artifact))
    save_prepared(args.out, ds)
    lengths = [x.shape[-1] / ds['fs'] for x in data]
    print(f'Saved {args.out}: {len(data)} recordings, labels {np.bincount(ds["label"]).tolist()}, '
          f'length {min(lengths):.1f}-{max(lengths):.1f} s')


if __name__ == '__main__':
    main()
