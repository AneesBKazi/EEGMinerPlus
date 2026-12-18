#!/bin/bash
#SBATCH --account=imanlab
#SBATCH --partition=dgx-a100,rtx8000,rtx6000
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=2
#SBATCH --mem=64G
#SBATCH --time=4-00:00:00
#SBATCH --job-name=eeg_music
#SBATCH --output=/autofs/space/vangelis_001/users/Anees/EEGminer/runs/logs/slurm_%x_%j.out

# One EEG-music model, all folds. Folds that already finished are skipped, so an interrupted run
# can simply be submitted again.
#
#   sbatch run_eeg_music.sh TASK MODEL [SUFFIX] [extra train_AI.py options]
#
#   TASK    name of a file in prepared/ without .pkl, e.g. therapy_pre_during, therapy_pre_during_noFp
#   MODEL   mag corr plv | vmag vcorr vplv | shallownet eegnet syncnet spdnet
#   SUFFIX  _pre = start from the filters pretrained on healthy music (vmag / vcorr / vplv only)
#           none = train from scratch (default)
#
# Do not submit a run that is still training on vangelis: both would write to the same folder.
# submit_eeg_music.sh checks this and submits everything that is still missing.

TASK=${1:-therapy_pre_during}
MODEL=${2:-vmag}
SUFFIX=${3:-none}
shift $(( $# < 3 ? $# : 3 ))
[ "$SUFFIX" = none ] && SUFFIX=""

ROOT=/autofs/space/vangelis_001/users/Anees/EEGminer
PY=/autofs/space/vangelis_001/users/Anees/Conda/envs/eegminer/bin/python
cd $ROOT || exit 1
export OMP_NUM_THREADS=2

INIT=()
case "$SUFFIX" in
  "")   ;;
  _pre) INIT=(--init runs/pretrain_music_$MODEL/pretrained.pt)
        [ -f "${INIT[1]}" ] || { echo "Missing ${INIT[1]}"; exit 1; } ;;
  *)    echo "Unknown suffix '$SUFFIX' (use _pre or none)"; exit 1 ;;
esac

FOLDS=runs/${TASK%_noFp}_svm_mag        # same people held out as in every other model
for f in prepared/$TASK.pkl $FOLDS/folds.json; do
  [ -f "$f" ] || { echo "Missing $f"; exit 1; }
done

echo "$(date) | $(hostname) | task $TASK | model $MODEL$SUFFIX | job ${SLURM_JOB_ID:-local}"
# Stop here if PyTorch cannot use the GPU; train_AI.py would otherwise fall back to the CPU.
$PY -W ignore -c "
import torch
assert torch.cuda.is_available(), f'no usable GPU: PyTorch {torch.__version__} needs a driver for CUDA {torch.version.cuda}'
print('GPU:', torch.cuda.get_device_name(0), '| test:', float(torch.ones(2, device='cuda').sum()))
" || { nvidia-smi; exit 1; }

$PY -u -W ignore train_AI.py --data prepared/$TASK.pkl --model $MODEL "${INIT[@]}" \
    --folds-from $FOLDS --out runs/${TASK}_$MODEL$SUFFIX "$@"
rc=$?
echo "$(date) | finished with exit code $rc"
exit $rc
