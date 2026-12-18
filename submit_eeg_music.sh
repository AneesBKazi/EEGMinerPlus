#!/bin/bash
# Submit every EEG-music run that is still missing, one cluster job per model. Run on the login node.
#
#   bash submit_eeg_music.sh          show what would be submitted (nothing is sent)
#   bash submit_eeg_music.sh go       submit
#   bash submit_eeg_music.sh go pre   submit one group only: scratch, pre, noFp or redo
#
# Skipped: finished runs, runs already in your cluster queue, and runs whose log changed in the last
# 30 minutes (still training on vangelis). Two jobs must never write to the same run folder, so stop
# the vangelis queues before using 'go', or they will start the waiting runs a second time.

ROOT=/autofs/space/vangelis_001/users/Anees/EEGminer
cd $ROOT || exit 1
GO=${1:-show}
ONLY=${2:-all}
if [ "$GO" = go ] && ! command -v sbatch >/dev/null; then
  echo "sbatch not found: run this on the cluster login node, not on vangelis."; exit 1
fi
QUEUED=$(command -v squeue >/dev/null && squeue -u "$USER" -h -o %j)

LIST=$(
  for t in therapy_pre_during therapy_pre_post therapy_during_post; do
    for m in vmag vcorr vplv; do echo "scratch $t $m none"; echo "pre $t $m _pre"; done
    for m in mag corr; do echo "noFp ${t}_noFp $m none"; done
    echo "redo $t spdnet none"
  done
  echo "redo music_enjoyment_musing corr none"
  echo "redo music_enjoyment_musing plv none"
  echo "redo music_enjoyment_musing eegnet none"
  echo "redo music_enjoyment_musing shallownet none"
  echo "redo music_rest_physionet syncnet none"
  echo "redo music_rest_physionet spdnet none"
  echo "redo music_valence_met spdnet none"
  echo "redo music_familiarity_interoception shallownet none"
  echo "redo music_familiarity_interoception syncnet none"
)   # music_enjoyment_musing spdnet is left out: it stops on a singular matrix and needs a code fix

n=0
while read -r group task model suffix; do
  [ "$ONLY" = all ] || [ "$ONLY" = "$group" ] || continue
  run=${task}_$model${suffix/none/}
  total=$(grep -c '^    \[' runs/${task%_noFp}_svm_mag/folds.json)
  finished=$(find runs/$run -name metrics.json 2>/dev/null | wc -l)
  if [ "$finished" -ge "$total" ]; then echo "done      $run"; continue; fi
  if grep -qx "eeg_$run" <<< "$QUEUED"; then echo "in queue  $run"; continue; fi
  if [ -n "$(find runs/logs/$run.log -mmin -30 2>/dev/null)" ]; then
    echo "vangelis  $run ($finished/$total folds, still training there)"; continue
  fi
  opt=()
  [ "$model" = shallownet ] && opt=(--partition=dgx-a100,rtx8000)      # needs a large GPU
  n=$((n + 1))
  if [ "$GO" = go ]; then
    sbatch --job-name=eeg_$run "${opt[@]}" run_eeg_music.sh $task $model $suffix < /dev/null
  else
    echo "SUBMIT    $run ($finished/$total folds done)"
  fi
done <<< "$LIST"
if [ "$GO" = go ]; then echo "$n jobs sent to sbatch."
else echo "$n jobs would be submitted. Nothing was sent; add 'go' to submit."; fi
