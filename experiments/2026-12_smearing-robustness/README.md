# Robustness of the taggers to smeared inputs (2026-12-14 →)

**Status:** submitted 2026-12-14 23:20 (git 66256fd): 7 one-GPU jobs 8873831–37, one seventh of the runs (12) each.

## Question
Are taggers whose encoders were pretrained with a contrastive loss (strong cutmix + mixup views) less sensitive to a
mismodelled input than the same tagger trained from scratch? First mismodelling: one feature at a time smeared on the
test sample, read at the cuts fixed on the nominal sample.

## Data
`data_parallel_preprocess_251112_152051`, test split (1.86 M jets, eventNumber % 100 in 97–99), cuts 20 < pT < 250 GeV,
|η| < 2.5 on the unsmeared values.

## Models
small_C downstream, stage `D_small_C_20261204_112700` of `2026-12_downstream-saint-small`: 14 cells (sc, ft_p0/1/2,
fr_p0/1/2, each without and with dropout 0.2) × 6 seeds, each run at its best validation-CE epoch. The alr3 cells
(aggregator lr 1e-3) later (owner, 2026-12-14).
small_RC (the owner's main model, 2026-12-15): stage `D_small_RC_20261202_120200`, the same 14 cells × 6 seeds;
prepared, to be submitted when the small_C shares end.

## Method
- **Fixed cuts.** For each run, the cut on D_b (f_c 0.2, f_τ 0.05) that gives 70 / 77 / 85 % b-efficiency on the nominal
  test sample (the simulation the tagger was calibrated on). The same cut is applied to the smeared sample (the data
  it could not be tuned on): b-efficiency, light, c and τ rejection there.
- **Smearing** (`src/fm4tag/analysis/perturbations.py`), on the physical values, padded tracks untouched:
  - relative (pT, the three track uncertainties): x' = x · exp(σε − σ²/2), log-normal, never changes the sign, mean x;
  - additive (η, d0, z0 sin θ, Δφ, Δη, q/p, the two significances): x' = x + σ · s_x · ε, s_x = the train std of x;
  - ε ~ N(0, 1), one per track (track features) or per jet (jet features);
  - two extra variants smear d0 (z0 sin θ) and rescale its significance by the same x'/x, keeping the significance
    = feature / uncertainty with the uncertainty unchanged.
- σ ∈ {0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5}. The noise depends on the config's seed, the batch and the smearing only:
  every model sees the same smeared jets, and every σ scales the same ε.
- Plots (next step): per feature and dropout block, rows = working points; b-efficiency, and light / c / τ rejection
  absolute and relative to σ = 0, mean ± std over the 6 seeds. No GN2 curve.

## Stages and configs
| What | Config / job |
|---|---|
| small_C: smeared rejections of the 84 runs | `configs/smearing_D_small_C.yaml`, `for i in $(seq 0 6); do sbatch slurm/smearing_job.sh $i/7; done` (1 GPU each; a resubmitted share skips its finished runs) |
| small_RC: the same for its 84 runs | `configs/smearing_D_small_RC.yaml`, `for i in $(seq 0 6); do sbatch slurm/smearing_job.sh $i/7 experiments/2026-12_smearing-robustness/configs/smearing_D_small_RC.yaml; done` (prepared) |
| figures | `configs/plots_smearing_D_small_{C,RC}.yaml` (ratios on symlog) and `..._linear.yaml` (linear); `..._even.yaml`, `..._linear_even.yaml` (main): the same with the σ points equally spaced on the x axis; `..._linear_even_no_frozen.yaml`: main without the frozen cells; `..._sigma_le_0.1.yaml`: these two with σ ≤ 0.1; with `scripts/plot_smearing_robustness.py` |

## Results
Pending (6 of 7 shares). Figures (`scripts/plot_smearing_robustness.py`), main format `plots/D_small_C_linear_even/{nodrop,drop}/{light,c,tau}/<smearing>.png`
(`configs/plots_smearing_D_small_C_linear_even.yaml`): rows WP 70 / 77 / 85, columns b-efficiency / nominal,
rejection, rejection / nominal on a linear y axis, the σ points equally spaced on the x axis; `summary.csv` next to
them. The same without the frozen cells: `plots/D_small_C_linear_even_no_frozen/`
(`configs/plots_smearing_D_small_C_linear_even_no_frozen.yaml`). Both again with σ up to 0.1 only:
`plots/D_small_C_linear_even_sigma_le_0.1/`, `plots/D_small_C_linear_even_no_frozen_sigma_le_0.1/` (configs `..._sigma_le_0.1.yaml`). Alternative formats in `plots/alternative/`:
`D_small_C/` (ratios as ratio − 1 on symlog, σ on symlog), `D_small_C_linear/` (linear y, σ on symlog),
`D_small_C_even/` (symlog ratios, σ equally spaced); configs `plots_smearing_D_small_C{,_linear,_even}.yaml`.
The small_RC configs mirror these.

## Folder layout
| Folder | Content | In git |
|---|---|---|
| `configs/` | configs of `scripts/smearing_robustness.py` and of the plots | yes |
| `slurm/` | `smearing_job.sh` | yes |
| `outputs/` | `<config>/per_run/<run>.csv` (+ `.yaml`: checkpoint, git commit, seed), logs | no |
| `plots/` | figures | no |
| `slides/` | method deck `method.pptx` (+ `method_google_16x9.pptx`), built by `make_method_deck.py` | yes |

## Related experiments
- `2026-12_downstream-saint-small`: the runs evaluated here.
- `dev/2026-12-14_smearing-smoke`: CPU smoke test of the script on real data.
