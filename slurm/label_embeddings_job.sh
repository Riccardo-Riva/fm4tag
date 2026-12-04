#!/bin/bash
# Embeddings per jet flavour of every run's best checkpoint (scripts/label_embeddings.py), one 2-GPU job:
#   GPU 0 and GPU 1: val check + test embeddings of half the runs each (<out_dir>/<run>.npz + .yaml)
#   then (CPU):      runs.csv (outliers), metrics.csv, val_check.csv
#
#   sbatch --output=<experiment>/outputs/logs/label_embeddings_%j.log slurm/label_embeddings_job.sh <config>
#   sbatch --export=ALL,RECOMPUTE=1 ...   redoes the runs already extracted
#
#SBATCH --job-name=label_embeddings
#SBATCH --partition=gpu-L40S-open,gpu-A40
#SBATCH --gres=gpu:2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --output=/storage3/DSIP/rriva/research/fm4tag/slurm/logs/label_embeddings_%j.log   # default; pass --output=<experiment>/outputs/logs/...

set -uo pipefail

REPO=/storage3/DSIP/rriva/research/fm4tag
CFG=${1:?usage: sbatch slurm/label_embeddings_job.sh <config>}
PY=$REPO/.venv/bin/python
EXTRA=()
[[ ${RECOMPUTE:-0} == 1 ]] && EXTRA=(--recompute)

cd "$REPO"
echo "node $(hostname)  git $(git describe --always --dirty)  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES  $(date)"
nvidia-smi -L

bash slurm/gpu_preflight.sh || { echo 'allocated GPUs still occupied'; exit 1; }

IFS=, read -r GPU_A GPU_B <<< "$CUDA_VISIBLE_DEVICES"
CUDA_VISIBLE_DEVICES=$GPU_A $PY scripts/label_embeddings.py --config "$CFG" --extract --part 0/2 "${EXTRA[@]}" &
PID_A=$!
CUDA_VISIBLE_DEVICES=$GPU_B $PY scripts/label_embeddings.py --config "$CFG" --extract --part 1/2 "${EXTRA[@]}" &
PID_B=$!
wait $PID_A; RC_A=$?
wait $PID_B; RC_B=$?
echo "extraction rc=$RC_A/$RC_B  $(date)"
[[ $RC_A -eq 0 && $RC_B -eq 0 ]] || exit 1

$PY scripts/label_embeddings.py --config "$CFG" --metrics; RC=$?
echo "metrics rc=$RC  $(date)"
exit $RC
