#!/bin/bash
# Smeared-input rejections of every run of a config (scripts/smearing_robustness.py), one 2-GPU job: each GPU takes
# half of the runs.  A run whose CSV exists is skipped, so a resubmitted job continues where the last one stopped.
#
#   sbatch experiments/2026-12_smearing-robustness/slurm/smearing_job.sh [<config> [<runs per GPU> [<out_dir>]]]
#
# The second and third arguments are for a timing test: e.g. 1 run per GPU into a separate out_dir.

#SBATCH --job-name=fm4tag-smearing
#SBATCH --partition=gpu-L40S-open,gpu-A40
#SBATCH --gres=gpu:2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/storage3/DSIP/rriva/research/fm4tag/experiments/2026-12_smearing-robustness/outputs/logs/smearing_%j.log

set -uo pipefail

REPO=/storage3/DSIP/rriva/research/fm4tag
EXP=$REPO/experiments/2026-12_smearing-robustness
CFG=${1:-$EXP/configs/smearing_D_small_C.yaml}
LIMIT=${2:+--limit $2}
OUT=${3:+--out-dir $3}
PY=$REPO/.venv/bin/python

cd "$REPO" || exit 1
echo "node $(hostname)  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES  git $(git rev-parse --short HEAD)  $(date)"
nvidia-smi -L
bash slurm/gpu_preflight.sh || { echo 'allocated GPUs still occupied'; exit 1; }

# One sequential read into the page cache: cold random NFS reads are ~8x slower.
TEST=$($PY -c "from omegaconf import OmegaConf; print(OmegaConf.load('$CFG').smearing_robustness.test_file)")
cat "$TEST" > /dev/null
echo "page cache warm  $(date)"

IFS=, read -r GPU_A GPU_B <<< "$CUDA_VISIBLE_DEVICES"
# shellcheck disable=SC2086  # LIMIT / OUT are empty or two words
CUDA_VISIBLE_DEVICES=$GPU_A $PY scripts/smearing_robustness.py --config "$CFG" --part 0/2 $LIMIT $OUT &
PID_A=$!
# shellcheck disable=SC2086
CUDA_VISIBLE_DEVICES=$GPU_B $PY scripts/smearing_robustness.py --config "$CFG" --part 1/2 $LIMIT $OUT &
PID_B=$!
wait $PID_A; RC_A=$?
wait $PID_B; RC_B=$?
echo "rc=$RC_A/$RC_B  $(date)"
[[ $RC_A -eq 0 && $RC_B -eq 0 ]]
