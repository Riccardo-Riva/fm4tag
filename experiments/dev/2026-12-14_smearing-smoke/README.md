# Smearing robustness: CPU smoke test (2026-12-14)

**Question.** Does `scripts/smearing_robustness.py` run end to end on a real small_C checkpoint and the real test
file (run selection, checkpoint rebuild, the 14 smearings resolved against the run's variables, metrics), and are
the nominal b-efficiencies at the working points?

**How.** `smoke.yaml` = `experiments/2026-12_smearing-robustness/configs/smearing_D_small_C.yaml` with 4096 test jets,
batch 2048, out_dir here; `sbatch smoke_job.sh` (cpu-all, first run only).

**Result** (job 8873299, git e36c495, 2026-12-14). Runs end to end: 84 runs selected in 14 arms, sc seed 4242 at
its best epoch (7), 4096 jets x 99 variants (nominal + 14 smearings x 7 sigmas) in 231 s on 4 CPU cores. 336 rows,
no NaN; b-efficiency at sigma 0 is 0.699 / 0.769 / 0.849 at WP 70 / 77 / 85 (4096 jets). One light rejection is inf
(no light jet passes at that cut: too few jets), so the plots must handle inf. The values are too few jets to read.
