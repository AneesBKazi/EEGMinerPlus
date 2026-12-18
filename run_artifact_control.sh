#!/bin/bash
# Train EEGminer on random vs artifact-matched windows (data from make_matched_AI.py). Restartable: finished folds are skipped.
cd "$(dirname "$0")"
PY=/autofs/space/vangelis_001/users/Anees/Conda/envs/eegminer/bin/python
export OMP_NUM_THREADS=2 PYTHONWARNINGS=ignore
for t in therapy_pre_during therapy_during_post workload; do for k in rand match regmatch; do for m in mag corr; do
  n=9; [ $t = workload ] && n=10
  echo "$PY -u train_AI.py --data prepared/${t}_ac$k.pkl --model $m --window-sec 2 --n-folds $n --seed 0 --no-train-metrics --out runs/artifact_control/${t}_${k}_$m > runs/artifact_control/logs/${t}_${k}_$m.log 2>&1"
done; done; done | xargs -P 6 -d '\n' -I{} bash -c '{}'
echo finished > runs/artifact_control/DONE
