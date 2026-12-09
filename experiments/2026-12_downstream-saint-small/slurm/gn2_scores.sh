#!/bin/bash
# GN2 trained on our data (salt run_20261106_092332, CE only, 8 seeds): class probabilities of each seed's best
# checkpoint (lowest val_loss in its file name, salt's own choice) on the val and test files, written by salt's
# PredictionWriter.  The checkpoint is COPIED to <OUT>/seed_<n>/ first: the writer puts
# <checkpoint stem>__test_<file stem>.h5 next to the checkpoint it is given, so the predictions stay in this
# repository and the salt run is only read.  A split already written is skipped; scripts/arm_test_metrics.py checks
# every file row by row against the split, so a truncated one cannot pass unnoticed.
#
#   bash experiments/2026-12_downstream-saint-small/slurm/gn2_scores.sh <seed> [<seed> ...]
#
# Runs on the GPU in CUDA_VISIBLE_DEVICES (salt test uses one device).  Env: OUT (default <experiment>/outputs/
# gn2_scores), SPLITS (default "val test"), SALT_ARGS (extra salt test arguments).

set -euo pipefail

REPO=/storage3/DSIP/rriva/research/fm4tag
EXP=$REPO/experiments/2026-12_downstream-saint-small
DATA=/storage3/DSIP/rriva/datasets/transforming-jet-flavor/data_parallel_preprocess_251112_152051
GN2=/storage3/DSIP/rriva/research/salt-ririva/slurm/scratch_lambda_scan/output/run_20261106_092332/scratch_bs_3000_lr_1e-3_ce_1.0_jc_0_lam_none_temp_none
SALT=/storage3/DSIP/rriva/research/salt-ririva/.venv/bin/salt
PY=$REPO/.venv/bin/python
OUT=${OUT:-$EXP/outputs/gn2_scores}
SPLITS=${SPLITS:-val test}
read -ra EXTRA <<< "${SALT_ARGS:-}"

for seed in "$@"; do
    versions=("$GN2"/seed_"$seed"/*/version_0)
    if [[ ${#versions[@]} -ne 1 || ! -f ${versions[0]}/config.yaml ]]; then
        echo "seed $seed: expected one version_0 with a config.yaml under $GN2/seed_$seed"
        exit 1
    fi
    run=${versions[0]}
    best=$(for ckpt in "$run"/ckpts/epoch=*-val_loss=*.ckpt; do
        loss=${ckpt##*val_loss=}
        echo "${loss%.ckpt} $ckpt"
    done | sort -g | head -1 | cut -d' ' -f2-)
    dir=$OUT/seed_$seed
    mkdir -p "$dir"
    cp --no-clobber "$best" "$dir/"
    ckpt=$dir/$(basename "$best")
    for split in $SPLITS; do
        file=$DATA/$split/output/pp_output_$split.h5
        pred=$dir/$(basename "$best" .ckpt)__test_pp_output_$split.h5
        if [[ -f $pred ]]; then
            echo "seed $seed $split: $pred exists, skipped"
            continue
        fi
        echo "=== $(date +%T)  seed $seed $split: $(basename "$best")"
        # cwd in the output directory: anything else salt might write lands there too
        (cd "$dir" && "$SALT" test --config "$run/config.yaml" --ckpt_path "$ckpt" \
            --data.test_file="$file" --trainer.callbacks+=salt.callbacks.PredictionWriter "${EXTRA[@]}")
        if [[ ! -f $pred ]]; then
            echo "seed $seed $split: salt wrote no $pred"
            exit 1
        fi
        "$PY" -c 'import sys, h5py, hdf5plugin; j = h5py.File(sys.argv[1], "r")["jets"]; print(j.shape[0], "rows;", ", ".join(j.dtype.names))' "$pred"
    done
done
