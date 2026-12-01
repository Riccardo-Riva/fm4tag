#!/bin/bash
# GN2's validation CE without class weights: the GN2 level of the from scratch / fine-tuned / frozen panels in
# configs/case_grid.yaml (those runs report the unweighted CE; salt logged only the class-weighted one).
# One array task per GN2 seed (salt run_20261106_092332, 8 seeds): salt test of the seed's best checkpoint on the
# validation file, then diagnostics/gn2_val_ce.py on the predictions -> outputs/gn2_val/seed_<s>/val_ce.csv.
# The checkpoint is symlinked into outputs/gn2_val/seed_<s>/ and salt runs from there, so the prediction file (written
# next to the checkpoint path it is given) and anything else salt writes stay in this repo.
#
#   sbatch experiments/2026-11_four-way-jc-dropout/slurm/gn2_val_ce.sh
#
#SBATCH --job-name=fm4tag-gn2-val-ce
#SBATCH --partition=cpu-all
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-7
#SBATCH --output=/storage3/DSIP/rriva/research/fm4tag/experiments/2026-11_four-way-jc-dropout/outputs/logs/gn2_val_ce_%A_%a.log

set -euo pipefail

REPO=/storage3/DSIP/rriva/research/fm4tag
HERE=${REPO}/experiments/2026-11_four-way-jc-dropout
SALT=/storage3/DSIP/rriva/research/salt-ririva
CELL=scratch_bs_3000_lr_1e-3_ce_1.0_jc_0_lam_none_temp_none
SWEEP=${SALT}/slurm/scratch_lambda_scan/output/run_20261106_092332/${CELL}
VAL=/storage3/DSIP/rriva/datasets/transforming-jet-flavor/data_parallel_preprocess_251112_152051/val/output/pp_output_val.h5
SEEDS=(42 424 4242 42424 424242 4242424 42424242 424242424)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
RUN=${SWEEP}/seed_${SEED}/${CELL}/version_0
OUT=${HERE}/outputs/gn2_val/seed_${SEED}

# Best checkpoint = lowest val_loss in the file names (salt kept the best 3 by its class-weighted validation loss).
CKPT=$(for c in "${RUN}"/ckpts/epoch=*-val_loss=*.ckpt; do
    echo "$(basename "$c" .ckpt | sed 's/.*val_loss=//') $c"
done | sort -n | head -1 | cut -d' ' -f2)
LINK=${OUT}/$(basename "${CKPT}")
mkdir -p "${OUT}"
ln -sfn "${CKPT}" "${LINK}"
cd "${OUT}"
echo "node $(hostname)  seed ${SEED}  checkpoint ${CKPT}  $(date)"

export OMP_NUM_THREADS=$((SLURM_CPUS_PER_TASK - 4))
"${SALT}/.venv/bin/salt" test \
    --config="${RUN}/config.yaml" \
    --ckpt_path="${LINK}" \
    --data.test_file="${VAL}" \
    --data.batch_size=1000 \
    --data.num_workers=4 \
    --trainer.accelerator=cpu \
    --trainer.precision=32-true \
    --model.model.init_args.encoder.init_args.attn_type=torch-math \
    --data.norm_dict="${RUN}/norm_dict.yaml" \
    --data.class_dict="${RUN}/class_dict.yaml" \
    --trainer.callbacks+=salt.callbacks.PredictionWriter

"${REPO}/.venv/bin/python" "${HERE}/diagnostics/gn2_val_ce.py" \
    --predictions "${LINK%.ckpt}__test_pp_output_val.h5" \
    --class-dict "${RUN}/class_dict.yaml" \
    --prefix "${CELL}" \
    --seed "${SEED}" \
    --checkpoint "${CKPT}" \
    --out "${OUT}/val_ce.csv"
echo "done $(date)"
