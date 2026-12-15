# EEG + fNIRS music emotion (separate project)

Side project inside EEGminer for the multimodal music dataset in `../open_access` (not in git).
The main EEGminer pipeline (`../*_AI.py`) stays for the other datasets.

## Data
- 44 healthy adults (`sub_info.csv`), 40 music trials of 60 s each (sub_21, 28, 43: 20 trials).
- Music in 4 groups: HAHV, HALV, LAHV, LALV (`music/`, ratings in `music/ratings.json`).
- Per trial: own ratings of valence, arousal, liking (1-9) in `eeg/sub_k/label.csv`.
- EEG: 2 channels, 250 Hz. fNIRS: 8 optode channels x (HbO, HbR, HbT), 25 Hz;
  channels 4 and 8 are short-separation (scalp). PPG: raw light of the same optodes, 25 Hz.

## Files
- `data_AI.py` — loader (`load()`, `target(recs, task)`).
- `quick_check_AI.py` — linear SVM check: EEG vs fNIRS vs EEG-fNIRS coupling, 10 subject-held-out folds.
  Results: `../runs/eeg_fnirs_music/quick_check.csv`.

## Run
```bash
python eeg_fnirs_music/quick_check_AI.py
```
