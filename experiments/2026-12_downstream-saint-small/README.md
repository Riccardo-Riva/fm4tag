# Downstream training of small_RC, small_C and normal_C: from scratch, fine-tuned, frozen (2026-12-02 →)

**Status (2026-12-09):** small_RC (stage `D_small_RC_20261202_120200`): 84 of 84 runs done; its test rejections
(job 8284685) pending. small_C (`D_small_C_20261204_112700`) 32 of 84 and the controls
(`D_small_RC_rnd_20261204_112705`) 16 of 30 done: the other 66 failed on 2026-12-05/06 with `OSError: [Errno 122]
Disk quota exceeded` (the home quota, filled by wandb's local copies of the uploaded checkpoints), 55 of them before
the lr decay. All 66 rerun from scratch (owner, 2026-12-09): old run folders moved to each stage's
`superseded_quota_20261206/`, packs 8284914–21 (small_C, 7) and 8284922–23 (controls, 2). normal_C later.

## Question
Does the contrastive pretraining of `2026-11_pretrain-saint-small` (P0 / P1 / P2) help the downstream tagger, fine-tuned
or with frozen encoders, against the same model trained from scratch; and does dropout 0.2 change that? One model at a
time, starting with small_RC (owner's focus: small_RC and small_C first, normal_C secondary).

## Data
`data_parallel_preprocess_251112_152051`: train 18.6 M / val 1.86 M / test 1.86 M jets, disjoint by event number
(duplicate check of 2026-10-28). The pretrainings used the pretrain split (39.68 M, labels unused).

## Model
small_RC (`saint_small_RC`, 3.5 M parameters with the head): model B's per-feature tokens of width 16, one RowCol stack
of depth 2 per object (column + row attention within the 512-jet chunk, QK RMS-norm); GN2-shaped aggregator (4 layers,
width 256, projection 128 + LayerNorm, mean pool) and head (128 → 64 → 32). Details in
`../2026-11_pretrain-saint-small/README.md`.

## Training methods
- **Cells** (7 types, each without and with dropout 0.2 = 14 cells):
  - `sc`: from scratch;
  - `ft_p0`, `ft_p1`, `ft_p2`: fine-tuned from P0 / P1 / P2; everything trains, the loaded parts at lr 1e-4, held at 0
    for epochs 1–2;
  - `fr_p0`, `fr_p1`, `fr_p2`: encoders and projectors frozen; the aggregator and the head train. After P0 the
    aggregator starts random (lr 1e-3, P0 never trains it); after P1 / P2 it starts from the pretrained one (lr 1e-4);
  - `*_d02`: dropout 0.2 in the attention and feed-forward of every encoder layer (column and row), of the aggregator,
    and in the head, as in the four-way test. Frozen encoders stay in eval mode, so there only aggregator + head.
- **Pretraining checkpoints:** one seed per pretraining type, the one with the lowest pretraining validation loss
  (rule of 2026-11-23), `last.ckpt` of `P_small_RC_20261126_123135`, which is also its best epoch (40):
  P0 seed 42 (5.4732), P1 seed 424 (5.7716), P2 seed 424 (0.2428; seed 42424: 0.2429).
  small_C, same rule, `P_small_C_20261126_231531` (last = best epoch for all three): P0 seed 42 (5.8463), P1 seed
  42424 (6.1589), P2 seed 424 (0.2797; seed 42: 0.2800).
- **Untrained-weights controls** (small_RC, `configs/D_small_RC_rnd.cells`): `ft_rnd_enc`, `ft_rnd_all`, `fr_rnd` and
  the first two with dropout, the same as `ft_p0`, `ft_p1`, `fr_p0` (and `_d02`) but loading a checkpoint of weights
  that were never trained (`slurm/untrained_ckpt.sh`, checked by `diagnostics/check_untrained_ckpt.py`). They test
  whether the ft / fr results come from the pretrained weights or from how the loaded parts are trained (lr 1e-4,
  held at 0 for epochs 1–2).
- **Protocol v1** (as `2026-11_four-way-jc-dropout`): CE only, **class-weighted** (b 1.5, c 1.5, light 1.0, τ 4.0, as
  GN2, so the GN2 same-data runs are a valid reference); batch 12800; AdamW lr 1e-3, pretrained parts lr / 10;
  gradient-norm clipping 1.0; no early stopping, best-validation-CE checkpoint; WSD with a 4-epoch warmup and linear
  decay over the last 20 %.
- **Epochs** (owner, 2026-12-02): 40 without dropout (constant to epoch 32, decay 33–40), 60 with dropout (constant to
  48, decay 49–60). Whether to train longer is decided from the curves.
  - `stable.ckpt` is saved at the end of the constant phase (epoch 32 / 48). To extend a run, resume it with a larger
    `trainer.max_epochs`: the schedule is rebuilt from `max_epochs`, so the lr stays constant up to the new decay
    (a decayed `last.ckpt` cannot be continued that way).
  - With and without dropout differ in length too (60 vs 40 epochs); the no-dropout runs can be extended to 60 from
    `stable.ckpt` if a like-for-like comparison is needed.
- **Seeds:** 4242, 42424, 424242, 4242424, 42424242, 424242424 (the four-way test's six), the same in every cell.

## Stages and configs
| Stage | What |
|---|---|
| `D_small_RC_20261202_120200` | `configs/D_small_RC.cells`, `CONFIG=saint_small_RC`, 14 cells × 6 seeds = 84 runs, packs 7979179–89 (10 × 2 GPUs), 2 runs per card (launch command in the cells header) |
| `D_small_C_20261204_112700` | `configs/D_small_C.cells`, `CONFIG=saint_small_C`: the same 14 cells (60-epoch dropout cells first), small_C's checkpoints, 84 runs, packs 8145396–400 (5 × 2 GPUs); 52 failed runs rerun in packs 8284914–21 |
| `D_small_RC_rnd_20261204_112705` | `configs/D_small_RC_rnd.cells`, `CONFIG=saint_small_RC`, 5 cells × 6 seeds = 30 runs, packs 8145401–04 (4 × 2 GPUs); 14 failed runs rerun in packs 8284922–23 |
| `D_small_RC_alr3_20261211_113832` | `configs/D_small_RC_alr3.cells`, `CONFIG=saint_small_RC`: the 10 cells that load an aggregator (ft/fr_p1, ft/fr_p2, ft_rnd_all, ± dropout) with `finetune.aggregator_lr=1e-3`, 60 runs, packs 8755145–48 (4 × 2 GPUs) |
| `D_small_C_alr3_20261211_113836` | `configs/D_small_C_alr3.cells`, `CONFIG=saint_small_C`: the same 8 cells without the rnd control, 48 runs, packs 8755149–52 (4 × 2 GPUs) |

Before launch: every cell composed with `saint_small_RC` (resolved epochs, `stable.ckpt` epoch, lr, backbone lr,
schedule, clipping, class weights, freezing, early stopping off, checkpoint monitor, which parts load from which
pretraining); `scripts/check_cell_dropout.py`: every dropout 0.2 in the `_d02` cells (16 encoder, 8 aggregator, 3 head),
0 elsewhere. Before the 2026-12-04 stages, the same for small_C (8 encoder dropouts: no row steps) and the controls;
recipes identical to small_RC's apart from the checkpoints; each checkpoint loaded into its model with warnings as
errors (encoders exact, P1 / P2 aggregator loaded).

Packing: `@mem` 20 GiB (bound: normal_RC's downstream peak at batch 12800 in the four-way test, 18.3–20 GiB; small_RC
needed about half of normal_RC's memory in pretraining); `@est` 4250 s/epoch (bound: normal_RC's CE shared on an L40S,
2720 s, × 1.56 for an A40). Both to be tightened from the first epochs.

Measured (two runs per card): peak reserved GPU memory `sc` / `ft_*` 8.6 GiB, `fr_*` 4.5 GiB, with dropout 7.9 / 3.4
GiB; time per epoch `sc` / `ft_*` 810 s on L40S, 1270 s on A40; `fr_*` 485 / 685 s; with dropout 1070–1820 s. The
bounds above were 2.3× (memory) and 3–5× (time) too high; no effect on this stage (2 runs per card is the cap, the
walltime has room), to be used for the small_C and normal_C stages.

## Results
Pending.

Test rejections (owner's choices 2026-12-04, `configs/test_metrics_D_small_RC.yaml`): light / c / tau rejection on
test of all 84 runs at WP 70 / 77 / 85, each run at its best epoch, against GN2 trained on the same data (salt
run_20261106_092332, 8 seeds, each seed's best checkpoint scored by salt's own test step: `slurm/gn2_scores.sh`).
Two versions: every model at GN2's b-tagging fractions (f_c 0.2, f_tau 0.05), and each run's own (f_c, f_tau) chosen on
validation at WP 77 (maximal c-rejection with light and tau rejection >= GN2's mean there), used at all three WPs.
One 2-GPU job, `slurm/test_metrics_job.sh` (inference, GN2 scores, metrics, then the plots of both
`plots_D_small_RC_*.yaml`, whose `c_rej_*` figures read `outputs/test_metrics/D_small_RC/per_run.csv`).

## Folder layout
| Folder | Content | In git |
|---|---|---|
| `configs/` | cells files (one per stage) and the YAML configs of the plot / analysis scripts | yes |
| `slurm/` | `untrained_ckpt.sh` (the controls' checkpoint), `gn2_scores.sh` (GN2's salt test outputs), `test_metrics_job.sh` (test rejections + plots); the stages use `slurm/ssl_pack.sh` | yes |
| `diagnostics/` | `check_untrained_ckpt.py` | yes |
| `outputs/` | stage folders, logs, `gn2_scores/` (GN2 checkpoints copied from the salt run and their predictions), `test_metrics/` (inference cache, per_run.csv, per_arm.csv) | no |
| `plots/` | every figure and metric table of the experiment | no |

## Related experiments
- `2026-11_pretrain-saint-small`: the P0 / P1 / P2 checkpoints (stages `P_small_RC_20261126_123135`,
  `P_small_C_20261126_231531`).
- `2026-11_four-way-jc-dropout`: protocol v1 and the dropout setting, on normal_RC from scratch.
- GN2 on the same data: salt `run_20261106_092332` (class-weighted val CE 0.6146 ± 0.0006, 8 seeds).
