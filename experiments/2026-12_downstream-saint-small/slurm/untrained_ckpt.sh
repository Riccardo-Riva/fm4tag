#!/bin/bash
# Untrained small_RC checkpoint in the pretraining format, for the control cells of configs/D_small_RC_rnd.cells
# (fine-tuned / frozen exactly like ft_pX / fr_p0, but from weights that were never trained).
#
# A pretraining run (P1's loss, seed 42) at learning rate 0: AdamW at lr 0 changes no weight (the model has no
# BatchNorm or other running statistics), so last.ckpt holds the initial weights.  Two runs, 1 and 3 training batches;
# diagnostics/check_untrained_ckpt.py then requires their weights to be bit-identical, the optimiser to have received
# gradients, and the weights to equal the model built from the same config and seed.  CPU, batch 1024.
#
#   sbatch experiments/2026-12_downstream-saint-small/slurm/untrained_ckpt.sh
#
#SBATCH --job-name=fm4tag-untrained-ckpt
#SBATCH --partition=cpu-all
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/storage3/DSIP/rriva/research/fm4tag/experiments/2026-12_downstream-saint-small/outputs/logs/untrained_ckpt_%j.log

set -euo pipefail

REPO=/storage3/DSIP/rriva/research/fm4tag
EXP=${REPO}/experiments/2026-12_downstream-saint-small
OUT=${EXP}/outputs/P_untrained_small_RC
OVERRIDES=(
    arm=pretrain chunk_size=512 datamodule.batch_size=1024 datamodule.num_workers=2
    pretrain.loss_weights.jet_contrastive=1.0 optimizer.lr=0 optimizer.schedule=cosine
    callbacks=smoke logger=csv trainer.accelerator=cpu trainer.devices=1 trainer.precision=32
    trainer.max_epochs=1 +trainer.limit_val_batches=1 seed=42
)

cd "${REPO}"
echo "node $(hostname)  git $(git rev-parse --short HEAD)  $(date)"
for n in 1 3; do
    RUN=${OUT}/steps_${n}
    mkdir -p "${RUN}"
    echo "=== $(date +%T)  ${n} training batch(es) -> ${RUN}"
    (cd "${RUN}" && "${REPO}/.venv/bin/fm4tag" --config-name=saint_small_RC "${OVERRIDES[@]}" \
        +trainer.limit_train_batches="${n}" experiment_name=untrained_small_RC output_dir="${RUN}")
done
echo "=== $(date +%T)  check"
"${REPO}/.venv/bin/python" "${EXP}/diagnostics/check_untrained_ckpt.py" \
    --run-a "${OUT}/steps_1" --run-b "${OUT}/steps_3" --config-name saint_small_RC -- "${OVERRIDES[@]}"
echo "=== $(date +%T)  done"
