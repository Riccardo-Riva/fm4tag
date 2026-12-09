#!/bin/bash
# Test-set rejections of the small_RC downstream runs against GN2 on the same data, and their plots; one 2-GPU job:
#   GPU A and GPU B: val + test inference of half the runs each (scripts/arm_test_metrics.py --infer, cached), then
#                    salt test of half the GN2 seeds each on val and test (slurm/gn2_scores.sh)
#   then (CPU):      per-run fraction search on val and rejections on test (per_run.csv, per_arm.csv), and the
#                    case-grid figures, c-rejection summaries included
#
#   sbatch experiments/2026-12_downstream-saint-small/slurm/test_metrics_job.sh [<config>]
#
# Measured on the SSL campaign's job: inference ~12 min and metrics ~27 min for 56 runs (16 workers).

#SBATCH --job-name=fm4tag-test-metrics
#SBATCH --partition=gpu-L40S-open,gpu-A40
#SBATCH --gres=gpu:2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/storage3/DSIP/rriva/research/fm4tag/experiments/2026-12_downstream-saint-small/outputs/logs/test_metrics_%j.log

set -uo pipefail

REPO=/storage3/DSIP/rriva/research/fm4tag
EXP=$REPO/experiments/2026-12_downstream-saint-small
DATA=/storage3/DSIP/rriva/datasets/transforming-jet-flavor/data_parallel_preprocess_251112_152051
GN2=/storage3/DSIP/rriva/research/salt-ririva/slurm/scratch_lambda_scan/output/run_20261106_092332/scratch_bs_3000_lr_1e-3_ce_1.0_jc_0_lam_none_temp_none
CFG=${1:-$EXP/configs/test_metrics_D_small_RC.yaml}
PLOTS=("$EXP/configs/plots_D_small_RC_by_dropout.yaml" "$EXP/configs/plots_D_small_RC_by_cell.yaml")
PY=$REPO/.venv/bin/python
export MPLBACKEND=Agg  # PNG only: a dead X11 forward would hang matplotlib

cd "$REPO" || exit 1
echo "node $(hostname)  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES  git $(git rev-parse --short HEAD)  $(date)"
nvidia-smi -L

bash slurm/gpu_preflight.sh || { echo 'allocated GPUs still occupied'; exit 1; }

# One sequential read into the page cache: cold random NFS reads are ~8x slower.
cat "$DATA/val/output/pp_output_val.h5" "$DATA/test/output/pp_output_test.h5" > /dev/null
echo "page cache warm  $(date)"

mapfile -t SEEDS < <(ls -d "$GN2"/seed_* | sed 's/.*seed_//')
HALF=$(( (${#SEEDS[@]} + 1) / 2 ))
echo "GN2 seeds: ${SEEDS[*]}"

stream() {  # <gpu> <part> <gn2 seed> ...: one GPU's share
    local gpu=$1 part=$2
    shift 2
    CUDA_VISIBLE_DEVICES=$gpu $PY scripts/arm_test_metrics.py --config "$CFG" --infer --part "$part" || return 1
    echo "inference $part done  $(date)"
    CUDA_VISIBLE_DEVICES=$gpu SALT_ARGS='--data.num_workers=6' bash "$EXP/slurm/gn2_scores.sh" "$@"
}

IFS=, read -r GPU_A GPU_B <<< "$CUDA_VISIBLE_DEVICES"
stream "$GPU_A" 0/2 "${SEEDS[@]:0:HALF}" &
PID_A=$!
stream "$GPU_B" 1/2 "${SEEDS[@]:HALF}" &
PID_B=$!
wait $PID_A; RC_A=$?
wait $PID_B; RC_B=$?
echo "GPU part rc=$RC_A/$RC_B  $(date)"
[[ $RC_A -eq 0 && $RC_B -eq 0 ]] || exit 1

$PY scripts/arm_test_metrics.py --config "$CFG" --metrics --workers 16 || exit 1
echo "metrics done  $(date)"

failed=0
for plot in "${PLOTS[@]}"; do
    echo "=== $(date +%T)  plot_case_grid.py --config $plot"
    $PY scripts/plot_case_grid.py --config "$plot" || failed=1
done
echo "plots done (failed=$failed)  $(date)"
exit $failed
