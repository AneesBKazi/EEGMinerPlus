"""Shared data utilities for the EEGminer training pipeline.

A *prepared dataset* (written by prepare_data_AI.py) is a pickle holding a dict:
    data      list of float32 arrays, one per recording, shape (channels, time)
    label     int array (n_recordings,), binary class 0/1
    subject   str array (n_recordings,), subject id used for subject-independent folds
    rec_id    list of str, a readable name per recording
    fs        sampling rate in Hz (128 for EEGminer models)
    ch_names  list of channel names
    task      task name, selects training presets (music_rest, female_male, emotion, workload)
    classes   [name of class 0, name of class 1]
    meta      dict with preprocessing settings
"""

import json
import pickle
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


# ----------------------------------------------------------------------------- I/O

def save_prepared(path, ds):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(ds, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_prepared(path):
    with open(path, 'rb') as f:
        ds = pickle.load(f)
    ds['label'] = np.asarray(ds['label'], dtype=np.int64)
    ds['subject'] = np.asarray(ds['subject']).astype(str)
    return ds


def write_json(path, obj):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)


def read_json(path):
    with open(path) as f:
        return json.load(f)


# ----------------------------------------------------------------------------- folds

def make_subject_folds(subjects, n_folds=10, seed=0):
    """Random subject-independent folds (paper sec. 4.2): every subject's recordings
    are in exactly one validation fold. Returns a list of lists of subject ids."""
    unique = np.unique(np.asarray(subjects).astype(str))
    if len(unique) < n_folds:
        raise ValueError(f'{len(unique)} subjects is fewer than {n_folds} folds')
    rng = np.random.default_rng(seed)
    unique = unique[rng.permutation(len(unique))]
    return [sorted(f.tolist()) for f in np.array_split(unique, n_folds)]


def fold_indices(subjects, val_subjects):
    is_val = np.isin(np.asarray(subjects).astype(str), np.asarray(val_subjects).astype(str))
    return np.where(~is_val)[0], np.where(is_val)[0]


def oversample(indices, labels, rng):
    """Repeat randomly chosen trials of under-represented classes until classes are balanced."""
    indices = np.asarray(indices)
    by_class = [indices[labels[indices] == c] for c in np.unique(labels[indices])]
    n_max = max(len(ix) for ix in by_class)
    out = [ix for ix in by_class]
    out += [rng.choice(ix, n_max - len(ix), replace=True) for ix in by_class if len(ix) < n_max]
    return np.concatenate(out)


# ----------------------------------------------------------------------------- windows

def window_samples(ds, window_sec):
    """Window length in samples. None -> use whole trials (all recordings must be equal length)."""
    lengths = np.array([x.shape[-1] for x in ds['data']])
    if window_sec is None:
        if lengths.min() != lengths.max():
            raise ValueError('Recordings have different lengths; set --window-sec to cut windows.')
        return int(lengths[0])
    w = int(round(window_sec * ds['fs']))
    if lengths.min() < w:
        raise ValueError(f'Shortest recording ({lengths.min()} samples) is shorter than the '
                         f'window ({w} samples).')
    return w


def eval_window_starts(n_time, w):
    """Consecutive non-overlapping windows, used for validation/testing (paper sec. 4.1)."""
    return list(range(0, n_time - w + 1, w))


def standardize(x, eps=1e-8):
    """Standardize each input by its total mean and std over channels and time (paper sec. 4.1)."""
    mean = x.mean(dim=(-2, -1), keepdim=True)
    std = x.std(dim=(-2, -1), keepdim=True)
    return (x - mean) / (std + eps)


# ----------------------------------------------------------------------------- metrics

def classification_metrics(y_true, prob, threshold=0.5):
    """UAR (= balanced accuracy, the paper's main metric), plus accuracy and ROC AUC."""
    y_true = np.asarray(y_true)
    prob = np.asarray(prob, dtype=float)
    y_pred = (prob >= threshold).astype(int)
    out = {'uar': float(balanced_accuracy_score(y_true, y_pred)),
           'acc': float((y_pred == y_true).mean()),
           'n': int(len(y_true))}
    out['auc'] = float(roc_auc_score(y_true, prob)) if len(np.unique(y_true)) == 2 else float('nan')
    return out
