#!/bin/bash
# Smeared-input rejections of one share of the runs of a config (scripts/smearing_robustness.py), on one GPU.
# Submit one job per share; a run whose CSV exists is skipped, so a resubmitted share continues where it stopped.
#
#   for i in 0 1 2 3 4; do sbatch experiments/2026-12_smearing-robustness/slurm/smearing_job.sh $i/5; done
#   sbatch .../smearing_job.sh <i/n> [<config> [<runs> [<out_dir>]]]     # runs, out_dir: for a timing test

#SBATCH --job-name=fm4tag-smearing
#SBATCH --partition=gpu-L40S-open,gpu-A40
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --time=14:00:00
#SBATCH --output=/storage3/DSIP/rriva/research/fm4tag/experiments/2026-12_smearing-robustness/outputs/logs/smearing_%j.log

set -uo pipefail

REPO=/storage3/DSIP/rriva/research/fm4tag
EXP=$REPO/experiments/2026-12_smearing-robustness
PART=${1:?usage: smearing_job.sh <i/n> [<config> [<runs> [<out_dir>]]]}
CFG=${2:-$EXP/configs/smearing_D_small_C.yaml}
LIMIT=${3:+--limit $3}
OUT=${4:+--out-dir $4}
PY=$REPO/.venv/bin/python

cd "$REPO" || exit 1
echo "part $PART  node $(hostname)  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES  git $(git rev-parse --short HEAD)  $(date)"
nvidia-smi -L
GPU_FREE_MIB_REQUIRED=12288 bash slurm/gpu_preflight.sh || { echo 'allocated GPU still occupied'; exit 1; }

# One sequential read into the page cache: cold random NFS reads are ~8x slower.
TEST=$($PY -c "from omegaconf import OmegaConf; print(OmegaConf.load('$CFG').smearing_robustness.test_file)")
cat "$TEST" > /dev/null
echo "page cache warm  $(date)"

# shellcheck disable=SC2086  # LIMIT / OUT are empty or two words
$PY scripts/smearing_robustness.py --config "$CFG" --part "$PART" $LIMIT $OUT
RC=$?
echo "rc=$RC  $(date)"
exit $RC
