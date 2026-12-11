"""Loaders for the music EEG datasets (OpenNeuro), used by prepare_data_AI.py.

Every loader returns (recs, fs, ch_names, classes, task) where recs is a list of
dict(data=(channels, time) array in microvolts, label=0/1, subject=str, rec_id=str).
Subject ids are prefixed with the dataset id so datasets can be pooled later.

  ds002721  Affective music listening (Daly et al. 2018), 31 healthy adults, 19 ch, 1000 Hz.
            Task music_rest: 40 music clips of 16 s (label 1) vs the two 300 s resting runs
            cut into consecutive 16 s segments (label 0). Same task as the EEGminer paper.
  ds004840  Music therapy in ICU burn patients, 9 patients x 2 sessions, 8 ch, 1024 Hz.
            Recordings before / during / after music-assisted relaxation; --contrast picks two
            phases (default pre during -> label 0 = pre, 1 = during).
  ds008701  MET music-induced emotion, 20 adults x 20 songs (120 s music), 66 EEG ch, 1000 Hz.
            Task music_valence: high-valence songs (HVHA, HVLA) = 1 vs low-valence (LVHA, LVLA) = 0,
            using the stimulus category; neutral songs dropped.
  ds003774  MUSIN-G, 20 adults x 12 songs (~2 min, eyes closed), 128 ch EGI, 250 Hz.
            Task music_enjoyment: enjoyed (rating 1-2) = 1 vs not enjoyed (4-5) = 0; neutral (3)
            dropped. In this dataset 1 = most enjoyable.

  physionet_auditory  PhysioNet auditory-eeg 1.0.0 (Abo Alzahab et al.), 20 adults, 4 ch (T7 F8 Cz P4),
            200 Hz, OpenBCI Ganglion. 2-min artifact-free segments (Segmented_Data, unfiltered).
            Task music_rest (same as ds002721): ex05-ex10 = native / non-native song / neutral
            music via in-ear or bone-conduction headphones (label 1) vs ex01 eyes-open rest,
            3 sessions (label 0). Eyes-closed rest (ex02) is left out: it differs from music by
            eye state, not only by music. Each 2 min recording is cut into 16 s segments.
  zenodo_phmd  Passive head-mounted display music listening (Cattan et al. 2019, Zenodo 2617085),
            12 adults, 16 ch, 512 Hz. Everyone listens to music (Bach inventions) in all 10
            one-minute blocks; the only label is the smartphone in the headset off (0) / on (1).
            Not a music contrast: use it as extra music-listening data for pretraining.
            Blocks are cut into 16 s segments. Task phmd_phone.
  zenodo_interoception  Music listening and recall / interoception (Tanaka lab, Zenodo 15086711),
            22 adults, 62 EEG ch, 256 Hz, already cleaned by the authors (0.5-40 Hz, ICA, mastoid
            reference). 120 trials of 12.8 s music, each with a familiarity rating 1-5
            (5 = very familiar, e.g. Jingle Bells). Task music_familiarity: familiar (4-5) = 1 vs
            unfamiliar (1-2) = 0; rating 3 dropped. Only the 12.8 s music part is kept.
"""
import csv
import re
from pathlib import Path

import numpy as np

MUSIC_SOURCES = ['ds002721', 'ds004840', 'ds008701', 'ds003774',
                 'physionet_auditory', 'zenodo_phmd', 'zenodo_interoception']
# Already cleaned by the dataset authors, so prepare_data_AI.py skips wICA by default.
PRECLEANED = {'zenodo_interoception'}


def _read_tsv(path):
    with open(path, encoding='utf-8-sig') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def _resample(x, fs, fs_out):
    """Anti-aliased polyphase resampling of (channels, time) from fs to fs_out."""
    if fs == fs_out:
        return x
    from fractions import Fraction
    from scipy.signal import resample_poly
    fr = Fraction(fs_out / fs).limit_denominator(1000)
    return resample_poly(x, fr.numerator, fr.denominator, axis=-1)


def _read_eeglab(f):
    """Read an EEGLAB file; returns None (with a warning) if the file is corrupt."""
    import mne
    try:
        return mne.io.read_raw_eeglab(f, preload=True, verbose='error')
    except (OSError, ValueError) as e:
        print(f'WARNING: skipping unreadable file {f} ({e})')
        return None


def _check(fs, ch, raw, f):
    if fs is not None and (float(raw.info['sfreq']) != fs or list(raw.ch_names) != ch):
        raise ValueError(f'{f}: sampling rate or channels differ from the first recording')
    return float(raw.info['sfreq']), list(raw.ch_names)


# ----------------------------------------------------------------------------- ds002721

def load_ds002721(root, clip_sec=16., skip_sec=2.):
    import mne
    root = Path(root)
    recs, fs, ch = [], None, None
    for sdir in sorted(root.glob('sub-*')):
        sid = sdir.name
        for run in range(1, 7):
            f = sdir / 'eeg' / f'{sid}_task-run{run}_eeg.edf'
            if not f.exists():
                continue
            raw = mne.io.read_raw_edf(f, preload=True, verbose='error')
            fs, ch = _check(fs, ch, raw, f)
            x = raw.get_data() * 1e6
            n = int(round(clip_sec * fs))
            if run in (1, 6):  # resting state: consecutive segments
                for k, s in enumerate(range(int(skip_sec * fs), x.shape[1] - n + 1, n)):
                    recs.append(dict(data=x[:, s:s + n].astype(np.float32), label=0,
                                     subject=f'ds002721_{sid}', rec_id=f'ds002721_{sid}_run{run}_rest{k:02d}'))
            else:  # music runs: code 788 = start of music
                ev = _read_tsv(f.with_name(f'{sid}_task-run{run}_events.tsv'))
                onsets = [float(e['onset']) for e in ev if e['trial_type'].strip() == '788']
                for k, o in enumerate(onsets):
                    s = int(round(o * fs))
                    if s + n <= x.shape[1]:
                        recs.append(dict(data=x[:, s:s + n].astype(np.float32), label=1,
                                         subject=f'ds002721_{sid}', rec_id=f'ds002721_{sid}_run{run}_music{k:02d}'))
    return recs, fs, ch, ['rest', 'music'], 'music_rest'


# ----------------------------------------------------------------------------- ds004840

DS004840_PHASES = {'pre': 'preMusicTherapy', 'during': 'musicTherapy', 'post': 'postMusicTherapy'}
DS004840_CH = ['Fp1', 'Fp2', 'T3', 'T4', 'C3', 'C4', 'O1', 'O2']
# sub-05 ses-01: the 'musicTherapy' file is 8 min and 'postMusicTherapy' is 21 min, the reverse of
# every other session (therapy ~20-30 min, post ~3-13 min). Likely swapped labels in the release.
DS004840_SUSPECT = {('sub-05', 'ses-01')}


def load_ds004840(root, contrast=('pre', 'during'), fs_out=256., keep_suspect=False):
    """Recordings come at 256, 512 or 1024 Hz and some lack ECG/EMG; we keep the 8 EEG
    channels and resample everything to fs_out (anti-aliased polyphase)."""
    import mne
    from fractions import Fraction
    from scipy.signal import resample_poly
    root = Path(root)
    neg, pos = contrast
    recs = []
    for f in sorted(root.glob('sub-*/ses-*/eeg/*_eeg.edf')):
        m = re.match(r'(sub-\d+)_(ses-\d+)_task-(\w+)_eeg\.edf$', f.name)
        phase = {v: k for k, v in DS004840_PHASES.items()}.get(m.group(3))
        if phase not in (neg, pos):
            continue
        if (m.group(1), m.group(2)) in DS004840_SUSPECT and not keep_suspect:
            continue
        raw = mne.io.read_raw_edf(f, preload=True, verbose='error')
        raw.pick(DS004840_CH)
        x = raw.get_data() * 1e6
        fs = float(raw.info['sfreq'])
        if fs != fs_out:
            fr = Fraction(fs_out / fs).limit_denominator(1000)
            x = resample_poly(x, fr.numerator, fr.denominator, axis=-1)
        recs.append(dict(data=x.astype(np.float32), label=int(phase == pos),
                         subject=f'ds004840_{m.group(1)}', rec_id=f'ds004840_{m.group(1)}_{m.group(2)}_{phase}'))
    return recs, fs_out, DS004840_CH, [neg, pos], f'therapy_{neg}_{pos}'


# ----------------------------------------------------------------------------- ds008701

def load_ds008701(root, start_sec=6., stop_sec=124.):
    import mne
    root = Path(root)
    cat = {(r['participant_id'], r['song_id']): r['Song Catergory'].strip()
           for r in _read_tsv(root / 'ratings.tsv')}
    recs, fs, ch = [], None, None
    for f in sorted(root.glob('sub-*/ses-*/eeg/*_task-music_eeg.set')):
        sid, song = f.parts[-4], f.parts[-3].replace('ses-', '')
        c = cat.get((sid, song))
        if c not in ('HVHA', 'HVLA', 'LVHA', 'LVLA'):
            continue
        raw = _read_eeglab(f)
        if raw is None:
            continue
        raw.drop_channels([c_ for c_ in raw.ch_names if c_.upper().startswith('EOG')])
        fs, ch = _check(fs, ch, raw, f)
        x = raw.get_data() * 1e6
        x = x[:, int(start_sec * fs):int(stop_sec * fs)]
        recs.append(dict(data=x.astype(np.float32), label=int(c.startswith('HV')),
                         subject=f'ds008701_{sid}', rec_id=f'ds008701_{sid}_{song}_{c}'))
    return recs, fs, ch, ['low_valence', 'high_valence'], 'music_valence'


# ----------------------------------------------------------------------------- ds003774

def load_ds003774(root, trim_sec=5., fs_out=250.):
    """Some subjects were recorded at 1000 Hz and some at 250 Hz; all are resampled to fs_out."""
    root = Path(root)
    lines = [l.split() for l in open(root / 'stimuli' / 'Behavioural_data') if l.strip()]
    enjoy = {(int(r[0]), int(r[1])): int(r[2]) for r in lines[1:]}
    recs, ch = [], None
    for f in sorted(root.glob('sub-*/ses-*/eeg/*_eeg.set')):
        sub, song = int(f.parts[-4].split('-')[1]), int(f.parts[-3].split('-')[1])
        e = enjoy.get((sub, song))
        if e is None or e == 3:
            continue
        raw = _read_eeglab(f)
        if raw is None:
            continue
        if ch is None:
            ch = list(raw.ch_names)
        if list(raw.ch_names) != ch:
            raise ValueError(f'{f}: channels differ from the first recording')
        fs = float(raw.info['sfreq'])
        x = raw.get_data() * 1e6
        x = x[:, int(trim_sec * fs):x.shape[1] - int(trim_sec * fs)]
        x = _resample(x, fs, fs_out)
        recs.append(dict(data=x.astype(np.float32), label=int(e <= 2),
                         subject=f'ds003774_sub-{sub:03d}', rec_id=f'ds003774_sub-{sub:03d}_song{song:02d}'))
    return recs, fs_out, ch, ['not_enjoyed', 'enjoyed'], 'music_enjoyment'


def _segments(x, n):
    """Consecutive non-overlapping segments of n samples along the last axis."""
    return [x[:, s:s + n] for s in range(0, x.shape[1] - n + 1, n)]


# ----------------------------------------------------------------------------- physionet_auditory

PHYSIONET_MUSIC = {5: 'native_inear', 6: 'nonnative_inear', 7: 'neutral_inear',
                   8: 'native_bone', 9: 'nonnative_bone', 10: 'neutral_bone'}


def load_physionet_auditory(root, seg_sec=16.):
    root = Path(root)
    d = next(root.glob('*/Segmented_Data'), None) or root / 'Segmented_Data'
    fs, ch = 200., ['T7', 'F8', 'Cz', 'P4']
    n = int(seg_sec * fs)
    recs = []
    for f in sorted(d.glob('s*_ex*.csv')):
        m = re.match(r's(\d+)_ex(\d+)(?:_s(\d+))?$', f.stem)
        sub, ex, ses = int(m[1]), int(m[2]), m[3]
        if ex == 1:
            label, name = 0, f'rest_s{ses}'
        elif ex in PHYSIONET_MUSIC:
            label, name = 1, PHYSIONET_MUSIC[ex]
        else:
            continue  # ex02 = eyes-closed rest
        with open(f) as fh:
            header = fh.readline().strip().split(',')[1:]
        if header != ch:
            raise ValueError(f'{f}: unexpected channels {header}')
        x = np.loadtxt(f, delimiter=',', skiprows=1, usecols=(1, 2, 3, 4), dtype=np.float64).T
        for k, seg in enumerate(_segments(x, n)):
            recs.append(dict(data=seg.astype(np.float32), label=label,
                             subject=f'physionet_auditory_s{sub:02d}',
                             rec_id=f'physionet_auditory_s{sub:02d}_{name}_seg{k}'))
    return recs, fs, ch, ['rest', 'music'], 'music_rest'


# ----------------------------------------------------------------------------- zenodo_phmd

PHMD_CH = ['Fp1', 'Fp2', 'FC5', 'Fz', 'FC6', 'T7', 'Cz', 'T8', 'P7', 'P3', 'Pz', 'P4', 'P8',
           'O1', 'Oz', 'O2']


def load_zenodo_phmd(root, block_sec=60., seg_sec=16.):
    from scipy.io import loadmat
    fs = 512.
    recs = []
    for f in sorted(Path(root).glob('subject_*.mat')):
        sub = int(f.stem.split('_')[1])
        d = loadmat(f)['data']
        x, stim = d[:, 1:17].T, d[:, -1]  # column 0 = time, 1-16 = EEG, last = trigger
        onsets = np.flatnonzero(stim)
        for b, o in enumerate(onsets):
            block = x[:, o:o + int(block_sec * fs)]
            phone = int(stim[o]) - 1  # trigger 1 = smartphone off, 2 = on
            for k, seg in enumerate(_segments(block, int(seg_sec * fs))):
                recs.append(dict(data=seg.astype(np.float32), label=phone,
                                 subject=f'zenodo_phmd_s{sub:02d}',
                                 rec_id=f'zenodo_phmd_s{sub:02d}_block{b:02d}_seg{k}'))
    return recs, fs, PHMD_CH, ['phone_off', 'phone_on'], 'phmd_phone'


# ----------------------------------------------------------------------------- zenodo_interoception

INTERO_DROP = ['A1', 'A2', 'BIP65', 'BIP66', 'AUX69', 'AUX70']


def load_zenodo_interoception(root, music_start=-8., music_sec=12.8):
    """Epochs run from -13 to 7 s: 4 s baseline, 1 s standby, then music from -8 s for 12.8 s."""
    import mne
    recs, fs, ch = [], None, None
    for f in sorted(Path(root).glob('mk*.fif')):
        sid = f.stem
        try:
            ep = mne.read_epochs(f, preload=True, verbose='error')
        except (OSError, ValueError) as e:
            print(f'WARNING: skipping unreadable file {f} ({e})')
            continue
        ep.drop_channels([c for c in INTERO_DROP if c in ep.ch_names])
        if fs is None:
            fs, ch = float(ep.info['sfreq']), list(ep.ch_names)
        if set(ep.ch_names) == set(ch):
            ep.reorder_channels(ch)  # files store the same channels in different orders
        if float(ep.info['sfreq']) != fs or list(ep.ch_names) != ch:
            raise ValueError(f'{f}: sampling rate or channels differ from the first recording')
        s = int(round((music_start - ep.tmin) * fs))
        x = ep.get_data()[:, :, s:s + int(round(music_sec * fs))] * 1e6
        md = ep.metadata
        for i in range(len(ep)):
            fam = md['familiarity'].iloc[i]
            if np.isnan(fam) or fam == 3:
                continue
            recs.append(dict(data=x[i].astype(np.float32), label=int(fam >= 4),
                             subject=f'zenodo_interoception_{sid}',
                             rec_id=f'zenodo_interoception_{sid}_trial{int(md["trial_number"].iloc[i]):03d}'))
    return recs, fs, ch, ['unfamiliar', 'familiar'], 'music_familiarity'


def load_music(source, root, contrast=None):
    if source == 'ds002721':
        return load_ds002721(root)
    if source == 'ds004840':
        return load_ds004840(root, tuple(contrast) if contrast else ('pre', 'during'))
    if source == 'ds008701':
        return load_ds008701(root)
    if source == 'ds003774':
        return load_ds003774(root)
    if source == 'physionet_auditory':
        return load_physionet_auditory(root)
    if source == 'zenodo_phmd':
        return load_zenodo_phmd(root)
    if source == 'zenodo_interoception':
        return load_zenodo_interoception(root)
    raise ValueError(source)
