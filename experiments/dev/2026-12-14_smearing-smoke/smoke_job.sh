#!/bin/bash
# CPU smoke test of scripts/smearing_robustness.py on real data: the first run of the small_C config, 4096 test jets.
#
#   sbatch experiments/dev/2026-12-14_smearing-smoke/smoke_job.sh
#
#SBATCH --job-name=fm4tag-smearing-smoke
#SBATCH --partition=cpu-all
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:45:00
#SBATCH --output=/storage3/DSIP/rriva/research/fm4tag/experiments/dev/2026-12-14_smearing-smoke/outputs/smoke_%j.log

set -uo pipefail
REPO=/storage3/DSIP/rriva/research/fm4tag
cd "$REPO" || exit 1
echo "node $(hostname)  git $(git rev-parse --short HEAD)  $(date)"
rm -rf experiments/dev/2026-12-14_smearing-smoke/outputs/per_run
.venv/bin/python scripts/smearing_robustness.py --config experiments/dev/2026-12-14_smearing-smoke/smoke.yaml --limit 1
echo "rc=$?  $(date)"
