# fm4tag diary

Plan, decision log and progress. One dated entry per session, newest last:
Done / Decisions / Numbers / Open questions / Next.

## 2026-11-25 — config refactor, step 1: one home for the optimiser and lr schedule

**Plan (config refactor, agreed today).**
1. One `optimizer` block for lr, weight decay and the lr schedule; the runner passes it to the module. *(this entry)*
2. Step 1b: one shared warmup / cosine / wsd function for both modules (code only, same lr curves).
3. Step 2: a `phase` group (`pretrain` | `finetune`) carries its module block, `monitor` and gradient clipping;
   `arm` (`scratch` | `finetune` | `frozen`) becomes a plain key of the finetune phase, checked by the runner, which
   derives `freeze_encoders` from it; `callbacks_finetune` goes away (`monitor: ${monitor}`).
4. Delete `ContrastiveDenoisingModule` (+ `modules/losses/`): not reachable from the runner or any config.

**Done.**
- `optimizer:` in both bases (`default.yaml`, `saint_reduced.yaml`) now holds `lr`, `weight_decay`, `schedule`,
  `warmup_frac`, `warmup_epochs`, `decay_frac`. The `pretrain` / `finetune` blocks no longer write them (before:
  lr / wd linked with `${}`, the schedule keys written twice and unlinked, so `finetune.schedule=wsd` was silently
  ignored by a pretraining).
- `runner/run.py`: passes `cfg.optimizer` to whichever module runs. Module signatures unchanged, so run configs
  written before today (lr inside the module block) still rebuild in `roc_comparison.py` & co.
- `optimizer.backbone_lr` (written by every arm) → `finetune.backbone_lr: null` in the base. The arms' values were
  redundant: FT / FR set `${optimizer.lr}`, which is what `null` already means in `FinetuneModule`; scratch and
  pretrain do not read it.
- Scripts: `report_deck.py` reads warmup / backbone lr from both the new and the old run-config layout;
  `make_wsd_cells.py` and `dropout_batch_sweep.py` write the new keys. `docs/usage.md` and the `hpo.py` docstring
  updated.
- Tests: `test_the_lr_schedule_is_written_only_in_optimizer` (layout rule + every optimizer key is a parameter of
  both modules); `test_run_builds_the_module_with_the_optimizer_block` (calls `run()` with `Trainer.fit` patched,
  pretrain + scratch; checked to fail when the runner does not pass the block); the HPO interpolation test now
  uses `lam: ${lambda}`.

**Decisions.**
- Default schedule: **wsd** (was cosine), for both pretraining and fine-tuning (rriva).
- Keep the name `optimizer` (229 cell overrides, the HPO search space and the report scripts use `optimizer.lr`).
- Fine-tuning gradient clipping default stays `null`; protocol-v1 cells set 1.0 (rriva, for step 2).
- Keep the name `arm` for the SC / FT / FR switch (rriva, for step 2).

**Numbers.** `uv run pytest` on 41cdcb5 + this working tree: 347 passed, 14 skipped, 1 failed
(`test_campaign_uses_the_disjoint_split`: `batch_size` 12800 is not a multiple of 8 · `chunk_size` = 4096; the
12800 is an edit in the working tree that predates this step).

**Open questions.**
- `unfreeze_at_epoch` after step 2: FT uses 2, FR 0, and step 2 leaves one default. Which arm sets it in its cells?
  (Only matters for FR from P1, whose pretrained aggregator would sit at lr 0 for 2 epochs with a default of 2.)
- `batch_size: 12800`: keep it and relax the test + base comment (multiple of `chunk_size` only), or go back?
- `optimizer.lr = 3e-4` was tuned under cosine (S3); with wsd as the default it is no longer a tuned value.
- Old cells in `experiments/` that use `finetune.schedule` / `optimizer.backbone_lr` no longer compose (records only).

**Check of `slurm/` and `experiments/` after step 1 (committed as be345a8).**
- `slurm/`: no script writes or reads a moved key. `pack_worker.sh` parses `arm=` only for the wandb `job_type`
  (to revisit in step 2, when pretraining becomes `phase=pretrain`). `ssl_pack.sh` refuses to launch with
  uncommitted config changes and composes every cell at launch, so an old-key cell fails at submission.
- T4way (running, 24/24 tasks claimed or done): the pack worker starts `fm4tag` from this checkout only when it
  claims a task, so the running trainings are not affected. Composed on be345a8, every queued T4way override line
  fails, first at `encoders=` (renamed `encoder` in a4577c4) and then at `finetune.schedule`. A task re-claimed after
  a pack job dies would fail at compose and be marked `.failed`. Both renames together compose all 24 lines and
  both P_v1 lines (checked with Hydra `compose`).
- Closed experiments: their cells / slurm scripts belong to the branch they ran on (README "Code" column); left
  unchanged.
- P_v1: cancelled 2026-11-25 (inspection log §14), but its README still says "running" and `experiments/README.md`
  says "planned".

Renames an old cell needs to run on main: `encoders` → `encoder` (a4577c4); `pretrain.|finetune.{schedule,
warmup_frac,warmup_epochs,decay_frac}` → `optimizer.*`; `optimizer.backbone_lr` → `finetune.backbone_lr` (be345a8).

**Next.** Step 1b (shared schedule function), after review.

## 2026-11-25 (evening) — SAINT-small: GN2-like aggregator and head, pretraining prepared, t4 stopped

**Done.**
- **SAINT-small sizes** (owner):
  - encoder `rowcol_concat_v1_small`: depth 2 (both encoders), 4 track row heads, `ff_mult` 2, track projector
    304 → 256 → 256;
  - aggregator `transformer_v1_small`: width 256 (= the track projector's output), 4 layers, 8 heads × 32,
    `ff_mult` 1, per-track projection 256 → 128 + LayerNorm;
  - head `mlp_v1_small`: 128 → 64 → 32, no dropout;
  - 3.56 M parameters with the head (GN2: 2.24 M).
- **Code:**
  - `TransformerAggregator` gets `proj_dim` and `final_norm` (off by default: model B's state_dict is unchanged).
    They are applied per track after the transformer, in GN2's order: salt's `out_proj`, then `out_norm`.
  - `MultiStreamClassifierHead.mlp_hidden` takes an int or a list.
  - `scripts/dropout_batch_sweep.py` gets `--config-name`.
  - Tests: `tests/test_aggregator.py` (+ the projection and norm), new `tests/test_heads.py`.
- **GN2 rebuilt** from salt's `config.yaml` (`run_20261106_092332` s42; the epoch-12 checkpoint loads with no missing
  keys). Depth-5 module summary in the inspection log §14; script in the session scratchpad (`gn2_summary.py`).
- **New experiment `experiments/2026-11_pretrain-saint-small/`** (README, `configs/P_small.cells`: P0 and P1 with the
  P_v1 recipe, `CONFIG=saint_reduced`).
  - Measurement job 7470396 (peak GPU memory and s/step of both cells at batch 12800) submitted. Pending at 21:30.
- **Four-way t4 (CE + JC + dropout) stopped.** The 4 A40 seeds (jobs 7385105/106) were cancelled at epoch 35, with
  their tasks marked `.failed` + `.cancelled`. The 2 L40S seeds had finished: best val CE 0.737 and 0.786, last 1.2.
- **Docs:**
  - P_v1 marked cancelled (its README and `experiments/README.md`);
  - README layout and docs list (`slurm/` is generic tools now; `experiments/`, `gpu_packing.md`, `DIARY.md` added);
  - `gpu_packing.md` launch example (cells path, `CONFIG=`);
  - `usage.md` group table;
  - inspection log §14 (SAINT-small, GN2 comparison) and §15 ("changed since then").

**Decisions** (owner):
- the SAINT-small sizes above;
- GEGLU kept (not ReLU), no register token, mean pool kept, jet pT/η not attached to the tracks;
- t4 cancelled;
- SAINT-small pretraining:
  - 40 epochs, WSD with warmup 2 epochs and decay over epochs 32–40;
  - 5 seeds per setting in the end;
  - seed 42 launched without a prior measurement (the measurement job 7470396 sat in the queue and was cancelled), one
    pretraining per card.

**Numbers.**
- Parameters (fine-tune phase): track encoder 1.60 M, jet encoder 0.04 M, aggregator 1.88 M, head 0.04 M.
- Aggregator layer at width 256: 8 × 32 attention 262 K; GEGLU feed-forward `ff_mult` 2 394 K (GN2's ReLU 263 K).
- Tests: `pytest -m "not ddp"` 349 passed, 1 failed (`test_campaign_uses_the_disjoint_split`, the batch 12800 open
  question above). The DDP suite was not run.
- Four-way best val CE so far (20:43): t1 CE 0.620–0.633, t2 CE + JC 0.624–0.630, t3 CE + dropout 0.622–0.629 (two
  seeds 0.653 and 0.663). GN2: 0.6137–0.6154.

**Open questions.**
- The other 4 seeds: two per card if a P0 and a P1 fit on one card (from seed 42's first epoch).
- Batch size, lr and `chunk_size` of `saint_reduced` are still model B's. The pretraining cells set batch 12800, lr
  1e-3 and chunk 512 themselves.
- `docs/param_scan_guide.md` describes a closed experiment's launcher (`2026-08_lambda-scan`). Should it move to that
  experiment's `notes/`?

**Next.**
- Committed up to b32f889. Not yet committed: `P_small.cells` (40 epochs, warmup 2, `@est`), the experiment README
  and this entry.
- Seed 42 (stage `P_small_s42_20261125_231824`, pack 7473289) is in the queue. After its first epoch: read
  `mem/gpu_peak_MiB` and the epoch time from its `metrics.csv`, then launch the other 4 seeds (`@mem` / `@est`
  measured).

## 2026-11-26 — four models, one base config each; P0 / P1 / P2 of three of them prepared

**Done.**
- **One base config per model** (owner):
  | Model | Base | Encoder | Parameters with the head |
  |---|---|---|---|
  | normal_RC (model B) | `default.yaml` (name kept: the base used without `--config-name`) | `rowcol_concat_v0` | 7.5 M |
  | normal_C | `saint_normal_C.yaml` (new) | `col_v0_normal` (new) | 2.2 M |
  | small_RC (SAINT-small) | `saint_small_RC.yaml` (was `saint_reduced.yaml`) | `rowcol_concat_v1_small` | 3.5 M |
  | small_C | `saint_small_C.yaml` (new) | `col_v1_small` | 2.1 M |
  - RC = column + row steps in the encoder, C = column steps only (the same column blocks and projectors).
  - `col_v0_normal` = model B's encoder minus its row steps (`col_v0` is a different, older encoder).
  - The new bases are copies of their RC base with only the encoder and `experiment_name` changed.
  - Every mention of `saint_reduced` updated (README, `usage.md` with a model table, `gpu_packing.md`, `ssl_pack.sh`,
    scripts' docstrings, encoder headers); earlier DIARY entries left as written.
- **Cells:** one file per model in `experiments/2026-11_pretrain-saint-small/configs/` (`P_small_RC.cells`,
  `P_small_C.cells`, `P_normal_C.cells`), cells `p{0,1,2}_<model>`, no `encoder=` (the base picks the model).
  `P_small.cells` and `P_col.cells` deleted (replaced).
- **Seed-42 pack of small_RC (7473289) cancelled** before it started (owner), so all runs go into the new stages.
  Its stage folder is renamed `..._CANCELLED_not_started`.
- **New `experiments/dev/`** (owner): short CPU / GPU tests as slurm jobs, logs in each test's `outputs/`.
  First test `2026-11-26_cpu-mem-estimate`: CPU memory of one real-batch pretraining step per cell, turned into a GPU
  estimate by model B's measured GPU peaks. Running as job 7477983; 7477911 and 7477912 were cancelled (`ff_mult` 2
  not wanted; then the rename).
- An uncommitted `ff_mult: 2` in `aggregator/transformer_v1_small.yaml` reverted to the committed 1 (owner).
- **Tests no longer pin the values of the shipped configs** (owner; rule added to CLAUDE.md § Testing):
  - removed (they only checked values): `test_campaign_uses_the_disjoint_split` (the failing one: batch 12800 is not
    a multiple of 8 × 512), `test_pretrain_arm_is_contrastive_only`, `test_only_pretraining_clips_gradients`,
    `test_campaign_logs_gpu_memory`, `test_campaign_logs_grad_norm`, `test_campaign_monitors_row_attention`,
    `test_default_config_has_exactly_one_identity_view`;
  - rewritten to set what they check: the checkpoint guard (`require_encoder_ckpt`), the optimizer-block wiring
    (compared with the composed config, not literals), QK-norm (the switch set by the test reaches every row
    attention), the class-dict test, the last-checkpoint test (no top-k count or monitor literal), the identity-view
    fixture (its own views);
  - kept: the layout tests and the tests that compose and build the configs.
- ruff: unused `import re` (`scripts/permutation_importance.py`) and `n_cat` (`scripts/profile_timing.py`) removed.
- **GPU memory estimated on CPU** (dev test, job 7477983; result in its README): `@mem` per cell with margin, P0 / P1 /
  P2 = small_RC 12 / 19 / 14 GiB, normal_C 9 / 20 / 16, small_C 6 / 12 / 8. Any 2 runs of small_RC or normal_C fit a
  card (40 GiB budget); small_C fits 3–5.
- **Launched** (two runs per card, `@est` 13300 s per shared epoch = 2 × normal_RC's P1 alone on an A40):
  - `P_small_RC_20261126_123135`: 12 runs, packs 7478206–08;
  - `P_normal_C_20261126_123145`: 12 runs, packs 7478209–10 (a third pack when a job slot frees).
- Checked: `tests/test_config_layout.py` 68 passed (4 bases); all 9 cells compose with their base, build, and give a
  finite loss + backward on a CPU toy batch; P1 / P2 send gradients to the encoders and the aggregator, P0 leaves the
  aggregator frozen.

**Decisions** (owner):
- The four models and their names above; `col_v0_normal` as normal_C's encoder name.
- This round: P0 / P1 / P2 of small_RC, small_C and normal_C, seeds 42 / 424 / 4242 / 42424 (36 runs; 4 seeds so that
  every card holds two runs), same recipe (40 epochs, batch 12800, lr 1e-3, WSD warmup 2 / decay 32–40, clip 1.0, no
  early stopping).
- small_C waits for small_RC's first timed epoch (an upper bound for small_C's time), then runs 3–4 per card.
- From now on model B is called normal_RC.
- Variant B of yesterday = small_C; the other candidates (A: encoder depth 4; C: depth 4 + 6-layer aggregator; D: row
  attention within the jet only) are not pursued.

**Numbers.**
- `pytest -m "not ddp"`: 371 passed, 14 skipped, 0 failed (DDP suite not run). `ruff check src tests scripts
  experiments/dev slurm`: clean (old notebooks and `experiments/2026-10_ssl-campaign/diagnostics/` still have
  findings).
- Pretraining trainable parameters: P0 small_RC 1.62 M, small_C 0.17 M, normal_C 0.15 M; P1 / P2 small_RC 3.50 M,
  small_C 2.05 M, normal_C 2.13 M.
- Model B's GPU peaks used for the calibration (P_full, batch 12288): P0 32.3, P1 40.8, P2 34.1 GiB. On CPU at batch
  2560 (float32), model B's P0 step took 34.1 GiB (job 7477912).

**Open questions.**
- The experiment folder is still called `2026-11_pretrain-saint-small` but now holds normal_C too. Rename it?

**Evening (23:15).**
- small_RC started at 20:05 / 20:17 (packs 7478206 node101, 7478207 node102; L40S). **The CPU memory estimate was 1.5–1.9×
  too low**: GPU peaks P0 16.6, P1 22.5, P2 15.3 GiB (estimated 8.6 / 13.6 / 10.2). Two P1 shared a card twice and the
  second ran out of memory after 1 min (p1 seeds 424 and 4242). Why, in the dev test's README.
- Fixed in the stage files, which the workers read at every claim:
  - small_RC `task_mem.tsv` → 17 / 23 / 16; the two P1 re-queued (folders kept as `seed_<s>_OOM_20261126`); the pending
    third pack will run them, each next to a P2.
  - normal_C (not started) → one run per card, `@mem` 40, `@est` 6650 s (normal_RC's P1 alone on an A40: an upper bound,
    normal_C does a subset of its work); two normal_C per card one after the other.
- small_C launched with small_RC's numbers as upper bounds (subset of its work): `@mem` 17 / 23 / 16, `@est` 9000 s;
  stage `P_small_C_20261126_231531`, packs 7597873–74.
- Measured, two per card on L40S (small_RC): P0 next to P0 61 min per epoch; P1 next to P2 91 min, P2 56 min.
- To watch: p2_small_RC seed 42's val loss went up, 1.54 → 3.60 → 3.25 (seed 424: 0.83 → 0.49 → 0.40).

**Next.**
- The third packs of normal_C (7599134) and small_C (7599135) submitted at 23:30 with `MAX_GPU_JOBS=12`: the owner allows
  going over the 10-job limit by the number of jobs that end during the night (four-way 7385112: last epoch of 80 at
  23:20; 7385110: 2 epochs left). 7385111 ends ~Fri 16:00.
- normal_C's first epoch: real peak → pairs for its later claims (`task_mem.tsv`, `tasks.tsv` EST).
- Check the re-queued small_RC P1 runs once pack 7478208 starts.

## 2026-11-27 — paper: scope, first full draft, latent-space plots

**Done.**
- Paper scope (owner + supervisor): λ scan out (mentioned only, refs IFAE2026/SIF2026), pretraining-strategy comparison
  + latent-space monitoring in; architecture comparison (small_RC / small_C / normal_C) as a placeholder.
- `paper/paper_draft_v1.tex`: first full draft (~4.5k words main text), structure of arXiv 2401.13536. Orange =
  provisional numbers (mixed protocols), red = TODO. Kinds-of-training table with dropout columns. Never compiled
  (no TeX here); keys, braces, environments checked statically.
- `paper/refs.bib`: +13 entries from a literature update (SuperJEPA, Elsharkawy pretraining objectives, Hsu FM, MLPF FM,
  Kakati prompting, Krupa tokenization, Zhao large-scale SSL, Papyan neural collapse, Rusak InfoNCE gap, ParMAT, SParTA,
  Suehara ParT Higgs factories, Brianti GNN FTAG), each built from the arXiv API record (+ Crossref when a DOI exists).
  Only open placeholder: `PLACEHOLDER_JetSet2_record`.
- Per-feature tokens: no jet tagger found that embeds each feature as its own token (searches 2026-11-27; closest is the
  per-feature binning baseline of a tokenisation study, arXiv 2610.13876).
- Latent-space plots for the paper: configs in `paper/figure_configs/` (latent_fourway, latent_methods_ce,
  latent_methods_jc, latent_pretrain), figures in `paper/figures/latent/`, CPU job 7662421 (0 failed).
  Numbers in `paper/factsheets/latent_space.md`.
- `scripts/plot_arm_epochs.py`: a run without `run_info.yaml` (cancelled before its first epoch ended) now counts as
  not completed instead of crashing (needed for the four-way stage with the cancelled t4 runs).

**Numbers.**
- Four-way, protocol v1, 6 seeds, best val CE: CE 0.6258 ± 0.0050, CE+JC 0.6262 ± 0.0023, CE+dropout 0.6360 ± 0.0174
  (median 0.6285), CE+JC+dropout 0.74–0.84. GN2 same data 0.6146 ± 0.0006.
- Global jet embedding at the best epoch: CE+JC erank 132 / U −3.91 vs CE 93 / −2.66; CE erank keeps growing while
  overfitting (59 → 93 → 113).
- Fine-tuning: the better the model, the further it leaves the pretrained geometry (track erank ~120 → 80 FT←P1,
  → 68 FT←P0+drop; FT←P0 stays at 110–118 and is worse than SC).

**Open questions.**
- Train-jet metrics and alignment need a checkpoint-evaluation script (only val metrics are logged): design proposed,
  not written.
- GN2 test rejections on the 18.6M slice (predictions exist) and class-weighted FT numbers: decide "beats GN2" vs
  "narrows the gap".

**Next.** Owner reviews the draft and the plots; then the checkpoint script (train jets + alignment) after go-on.

## 2026-11-27 → 12-02 — four-case plots, pretraining outcome, small_RC downstream launched

**Done.**
- `scripts/plot_case_grid.py` + `experiments/2026-11_four-way-jc-dropout/configs/case_grid.yaml`: lowest val CE of the
  four cases (CE / CE+JC / CE+dropout / CE+JC+dropout) per kind of training (from scratch, fine-tuned, frozen: the
  SSL-campaign + D_drop runs; the four-way test separately), and per-training epoch figures (CE, effective rank,
  uniformity). The pretraining (P0 / P1) is read from each run's config and shown in the labels. GN2 level drawn only
  where the loss matches (class-weighted: the four-way test). No titles or footnotes in the images (owner).
- GN2's unweighted val CE: job + script prepared (`slurm/gn2_val_ce.sh`, `diagnostics/gn2_val_ce.py` in the four-way
  experiment), not run (see Numbers: it would mislead).
- `2026-11_pretrain-saint-small`: all 36 runs finished 40 epochs (2026-12-01); results and failures in its README.
- `notebooks/261201_small-normal_RC-C_Pretrain_inspection.ipynb`: run table, per-epoch metrics, run summary
  (last vs best), `select(query, EXCLUDE)`, mean ± std curves, per-run final values, step-level spikes.
- New experiment `2026-12_downstream-saint-small`: stage `D_small_RC_20261202_120200`, 84 runs, packs 7979179–89
  (10 × 2 GPUs, 2 runs per card), submitted 2026-12-02 12:10, pending.

**Decisions (owner).**
- Focus on small_RC and small_C; normal_C secondary (2026-11-27).
- Downstream of small_RC: SC, FT and FR from P0 / P1 / P2, CE only, protocol v1 (class-weighted CE, batch 12800, lr 1e-3,
  pretrained parts 1e-4, clip 1.0, WSD 4-epoch warmup + 20 % decay, no early stopping), 6 seeds; each also with
  dropout 0.2 as in the four-way test. FR = encoders frozen, aggregator + head train.
- One pretraining seed per type, the lowest pretraining val loss: P0 s42, P1 s424, P2 s424 (`last.ckpt` = epoch 40).
- 40 epochs without dropout, 60 with; whether to train longer is decided from the plots. A `stable.ckpt` at the end of
  the constant phase (32 / 48) makes that possible (resume with a larger max_epochs; the schedule is rebuilt from it).

**Numbers.**
- Pretraining, last-epoch val loss (healthy seeds): P0 small_RC 5.47–5.50, small_C 5.85–5.89, normal_C 5.71–5.75;
  P1 5.77–5.79 / 6.16–6.24 / 5.97–6.01; P2 0.243–0.245 / 0.280–0.283 / 0.241–0.242.
- Damaged pretrainings: p2_small_RC s42 (broke in warmup, 2.98); loss spikes in the constant-lr phase in
  p1_small_RC s4242 (epoch 26, last 7.17 vs best 5.90), s42 (epoch 28, 6.43 vs 5.90), p1_small_C s4242 (epoch 30,
  12.64 vs 6.31), p2_small_C s42424 (epoch 36, 0.371 vs 0.304). Never in P0 or normal_C.
- GN2 test predictions (s424242424): CE 0.650 unweighted vs 0.612 class-weighted. GN2 trained with class weights looks
  worse than every unweighted-CE run on the unweighted CE, so a GN2 line is drawn only next to class-weighted runs.
- Peak GPU memory of the pretrainings (GiB, P0 / P1 / P2): small_RC 16.7 / 22.7 / 15.4, small_C 13.1 / 19.0 / 11.7,
  normal_C 21.2 / 30.0 / 23.0.

**Open questions.**
- The spikes: only P1 / P2 of the small models, which share the GN2-shaped aggregator; untested hypothesis.
  small_RC P1 has 2 healthy seeds (below 3): new seeds or a recipe fix before its comparisons rely on seed spread.
- With / without dropout differ in length (60 vs 40 epochs) in `D_small_RC`.

**Next.** Check the first minutes and first epochs of `D_small_RC` (all tasks start; real memory and s/epoch to
tighten `@mem` / `@est`); then small_C and normal_C stages.

## 2026-12-03 — paper: draft restyled like the reference papers (v2)

**Done.**
- Read the five papers the owner put in `paper/papers/` (GN1, GN3 and scaling "Carpe Datum" ATLAS PUB notes; GN2
  Nat. Commun.; OmniLearn) for how they present things, and rewrote the draft in that style as
  `paper/paper_draft_v2.tex`. `paper_draft_v1.tex` is unchanged.
  - Physics-first introduction (why flavour tagging, lifetime signatures, two-stage → GN1/GN2/GN3), related work
    folded in, ending with four numbered questions and a section roadmap.
  - New dataset section with a short ID summary, the GN2 labelling, and a table of the 21 input variables.
  - A GN3-style table "this paper vs GN2"; the variants table moved to the architecture-comparison placeholder.
  - Results open with D_b, working point and rejection; each symbol defined after its equation.
- Independent review of v2 against v1, fact sheets and the paper texts by one agent; fixes applied (dropped hedges
  restored, unsupported wording toned down to what the sources say, labelling copied from GN2, table layout).
- `refs.bib`: added `CMS:2008` (CMS detector paper, verified with Crossref). 153 entries, no duplicates.

**Decisions.** v2 is a separate file so the two can be compared; the owner chooses which one to continue.
Later the same day (owner): the paper tests tabular-transformer methods on JetSet and is not an ATLAS paper. The
detector paragraph is removed; the introduction keeps GN2 and the CMS tagger and only cites GN3; JetSet jets are
anti-kt R = 0.4 (owner), now stated with `Cacciari:2008gp` (added to `refs.bib`, verified with Crossref).

**Numbers.** v2 ≈ 7.8k words vs 5.5k in v1 (+40%), above the 6–8 page budget.

**Open questions.**
- Found by the review and already wrong in v1: the first-campaign FT/FR finals use both pretraining seeds (2 × 2 runs,
  `factsheets/ssl_campaign.md`), not "the best pretraining seed" or "one pretraining seed". Fixed in v2 with a blue
  note; to be checked for the dropout and protocol-v1 runs.
- "At equal light- and τ-jet rejection" means both models pass the constraint against the reference (GN2v01 score in
  JetSet), not that their rejections are equal; reword once the final numbers exist.

**Next.** Owner reads v2. Then choose cuts for the page budget (candidates: detector paragraph, tabular-literature
paragraph, repeated JetSet2 text). Still pending: training-jet metrics + alignment script; C claims after the
protocol-v1 runs.

## 2026-12-04 — paper: back to v1, new outline, small_RC only (v3)

**Done.**
- `paper/paper_draft_v3.tex`: v1 restructured with the owner's outline (Introduction; Related work; Dataset;
  Architecture and training: architecture, views and losses, evaluation metrics, pretraining strategies, downstream
  strategies; Results: pretraining, strategies, latent space; Conclusions and outlook) + Appendix A (hyper-parameters).
  v1 and v2 unchanged.
  - Sections 1–4.3 written for small_RC (2 encoder blocks, track embedding 256, GN2-shaped aggregator 4 × 256 with
    projection 128 + LayerNorm, GN2's head, 3.56 M). Abstract left as a TODO with its planned content.
  - 4.3 = classification metrics (class-weighted val CE, D_b, WP 70/77/85, common vs per-run optimised fractions at
    WP 77 against GN2 same data) + latent metrics (epoch-level, and per flavour on test at the best checkpoint, MAD
    outlier rule).
  - 4.4–5.3 filled from `2026-11_pretrain-saint-small` (small_RC) and `2026-12_downstream-saint-small` (D_small_RC),
    numbers orange; normal_RC results (first campaign, four-way, label scan, lr search) removed.
  - Kept from v2: anti-kt R = 0.4 + Cacciari:2008gp, GN2's labelling, GN2/UParT described and GN3 only cited,
    TabTransformer = categorical columns only.
  - Eight proposed paper figures as `\figtodo` with captions describing each proposal (model diagram; 3 × 3 pretraining
    curves; strategy summary with val CE and rejection ratios to GN2; rejection vs b-efficiency; val CE vs epoch;
    latent metrics vs epoch; geometry vs performance, one point per run; per-flavour geometry).
- Checked statically (no TeX): 79 cited keys, none missing in `refs.bib`, all 75 of v1's still cited (+ Bommasani,
  Cacciari, PyTorch, Lightning); braces and environments balanced; no undefined refs; ASCII only.

**Decisions (owner).** v1's style over v2's; the paper's results come only from the small_RC experiments, later small_C
and a smaller RC model; the paper figures are to be redesigned for publication (the current ones are for exploration).

**Numbers** (small_RC, read from the run logs).
- Pretraining, last epoch, seeds without spikes: P0 L_trk 2.50 / L_jet 2.98, track erank 162 (of 256), U −3.94,
  jet-feature erank 62.6 (of 128), U −3.85; P1 L_trk 2.53 / L_jet 3.00 / L_JC 0.258, global erank 144, U −3.93;
  P2 L_JC 0.244, jet-feature erank 1.0 (U 0.00), track erank 84 (U −0.17), global erank 126.
- Downstream best val CE: see `plots/D_small_RC/by_dropout/cases.csv` (FT←P0 + dropout 0.6125 ± 0.0004, GN2 same data
  0.6146 ± 0.0006, SC 0.6230 ± 0.0057). Best epochs: SC 7–11 of 40; FT←P0 + dropout 52–60 of 60.
- FT←P0 + dropout, start → best epoch: track erank 157 → 97, U −3.94 → −0.53; global erank 134 → 53. FT←P1 + dropout
  track erank 155 → 84 (moves further in rank but is worse): "the best model moves furthest" holds for U and the
  global rank only.

**Open questions.**
- GN2's D_b uses f_c = 0.2, f_τ = 0.05 (GN2 paper); our common fractions use f_τ = 0.01 (GN2's c-tagging value).
  Switch, or stop calling them "GN2's fractions".
- Register token: in our GN2 reference (Salt config); is it in the published GN2?
- Which proposed figures to build first; whether limitations stay in the conclusions (no Discussion section).

**Next.** Owner reads v3 and picks the figures; then plot scripts (texts in YAML, cpu-all jobs) after go-on.

## 2026-12-04 → 12-09 — small_C downstream, test c-rejection vs GN2 (prepared), runs lost to the home quota

**Done.**
- Six commits of the pending work, one per task (owner's request); `paper/papers/` left out (owner to decide).
- Launched at git fd05b36 on 12-04: `D_small_C_20261204_112700` (the 14 D_small_RC cells on saint_small_C, 84 runs,
  packs 8145396–400) and `D_small_RC_rnd_20261204_112705` (the 30 untrained-weights controls, packs 8145401–04). All
  workers had exited by 12-06 16:40; `D_small_RC_20261202_120200` finished with 84 / 84 completed.
- Mean ± standard-error version of every epoch figure (`epoch_mean` → `*_mean.png`, `scripts/case_grid_epochs.py`).
- Test c-rejection against GN2 trained on our data, prepared but not run (needs one 2-GPU job):
  `scripts/arm_test_metrics.py` reads the reference as one model per seed from salt's prediction files (each checked
  row by row against the split; floors = mean over the GN2 seeds); `slurm/gn2_scores.sh` (salt test of each seed's
  best checkpoint, copied into `outputs/gn2_scores/`); `slurm/test_metrics_job.sh`; `configs/test_metrics_D_small_RC.yaml`;
  six summary figures per plot config (c-rej at WP 70 / 77 / 85, fractions (0.2, 0.01) and per-run optimised at WP 77
  on val; runs with no feasible pair as crosses). New tests `test_arm_test_metrics_reference.py`,
  `test_case_grid_summary.py`; 27 passed, ruff clean. salt CLI checked on CPU (job 8146728, seed 42, 3000 val jets):
  GN2's four probability columns written under `outputs/gn2_scores_check/`, nothing written into the salt run.
- Label-embedding metrics + plots of the 14 small_RC models (jobs 8146704 / 05); outliers excluded by the MAD rule:
  sc s4242, sc s4242424, fr_p0_d02 s424242.
- Overview decks `slides/overview.pptx` and `slides/overview_google_16x9.pptx` (pretraining techniques, the 7
  downstream trainings (+ dropout), the four models).
- New model smaller_RC (12-09, not trained yet): `saint_smaller_RC.yaml` + `encoder/rowcol_concat_v2_smaller.yaml` +
  `aggregator/transformer_v2_smaller.yaml` (head `mlp_v1_small` reused). Owner: halve every embedding whose effective
  rank is logged: jet-feature projection 128 → 64, track projection 256 → 128 (= aggregator width), aggregator
  per-track projection 128 → 64, so z_jet 256 → 128. Claude's choices, to confirm: aggregator 4 heads × 32 (per-head
  width kept, inner = token width), track projector hidden 256 kept, encoder backbone and GN2's head unchanged.
  2.10 M parameters (small_RC 3.56 M); the encoder backbone, where most of the compute is, is small_RC's.
  `tests/test_config_layout.py`: 82 passed (14 on the new base).
- Config comments cleaned (owner, 12-10): every file in `src/fm4tag/configs/` keeps a 1-2 line header and short
  "what" comments on non-obvious keys or code requirements; references to other configs and models, stages,
  dates, names, measurements, history and GN2 comparisons removed (the 27 tracked files: 1,553 → 1,080 lines). Every file parses to
  the same content as before (checked file by file), so runs composing from it are unchanged; layout tests 82
  passed. New CLAUDE.md rule under Code conventions.

**Failure.** 66 runs ended `failed` with `OSError: [Errno 122] Disk quota exceeded` (12-05 22:31 → 12-06 16:38): the
home quota. `logger.wandb.log_model: true` uploads checkpoints, and with the `stable_checkpoint` callback (save_top_k
-1) Lightning uploads at each of its saves, i.e. at the end of the constant-lr phase; wandb keeps a copy of every
upload in `~/.cache/wandb` (115 GB on 12-09) and stages in `~/.local/share/wandb` (18 GB); home total 181 GB.
- 11 had trained to the last epoch, only the final upload failed: small_C sc ×2, fr_p2_d02 ×2; rnd fr_rnd ×3,
  ft_rnd_all_d02 ×4. Their `run_info.yaml` says failed, so run selection skips them.
- 55 stopped at the end of the constant phase (epoch 32 of 40 / 48 of 60), before the lr decay: small_C ft_p0, ft_p1,
  ft_p2, fr_p0, fr_p1, fr_p2 (6 each), ft_p2_d02 ×6, fr_p2_d02 ×4, fr_p1_d02 ×2; rnd fr_rnd ×3, ft_rnd_all ×4. Each
  has `stable.ckpt` and `last.ckpt` at that epoch.

**Numbers** (best val CE, mean ± std over the runs that reached the last epoch, n = 6 unless given).
- small_C: SC 0.6198 ± 0.0011; SC + dropout 0.6225 ± 0.0064; FT←P0 + dropout 0.6168 ± 0.0006; FT←P1 + dropout
  0.6255 ± 0.0007; FR←P0 + dropout 0.6582 ± 0.0005; FR←P1 + dropout 0.7012 ± 0.0024 (n = 4).
- small_RC controls vs D_small_RC: untrained encoders, fine-tuned (ft_rnd_enc) 0.6188 ± 0.0007 vs FT←P0 0.6473 ±
  0.0011 and SC 0.6230 ± 0.0057; with dropout 0.6270 ± 0.0029 vs FT←P0 + dropout 0.6125 ± 0.0004. Without dropout
  the P0 weights do worse than untrained weights trained the same way; with dropout they do better.
  ft_rnd_all + dropout 0.7048 ± 0.0073.

**Decisions (owner, 12-09).**
- The owner cleared the home cache (home 9.9 GB after). `log_model` unchanged.
- All 66 failed runs rerun from scratch, not resumed: a resumed fit logs to a new `version_1` (the CSV logger deletes
  an existing `metrics.csv` in its folder), and the readers (`plot_val_curves.find_metrics`, the best-checkpoint
  lookup) take only the newest version; the 11 full-length ones too. Old run folders moved to each stage's
  `superseded_quota_20261206/` (not deleted); packs 8284914–21 (small_C, 7) and 8284922–23 (controls, 2).
- Test c-rejection of D_small_RC submitted first: job 8284685 (84 runs selected, 14 arms × 6).
- Pending work committed by Claude at the owner's request (local, not pushed).
- Common fractions switched to GN2's b-tagging values, f_c = 0.2, f_τ = 0.05 (was 0.01, the f_τ of GN2's c-tagging
  D_c): GN2 paper arXiv:2505.19689v2 p. 5 (D_b: f_c 0.2, f_τ 0.05; D_c: f_b 0.3, f_τ 0.01). GN2's own fractions in
  the test metrics, hence the floors of the per-run search, change with them. Edited before job 8284685 started;
  paper v3 (i) updated and its note removed.

**Open questions.**
- wandb's checkpoint copies will grow in `~/.cache/wandb` again (66 reruns).
- c-rejection job 8284685 done 12-09 20:08 (84 runs + 8 GN2 seeds, f_τ 0.05, 12 figures). The optimised fractions
  sit on the search grid's upper edge in 44 of 84 runs (21 at f_c 0.148 of fc_max 0.15, 16 at f_τ 0.118 of
  ftau_max 0.12): the box is too small (it is even below GN2's own f_c 0.2), so the optimised figures understate
  c-rejection; widen it and rerun `--metrics` (CPU, inference cached). 12 runs infeasible: all fr_p1_d02 and fr_p2_d02.
- `scripts/arm_test_metrics.py` is 368 lines (over ~300).

**Next.** c-rejection plots of D_small_RC (job 8284685) → the reruns (~1–1.5 days) → same plots and test metrics for
small_C and the controls.

## 2026-12-11 — run health, the aggregator learning rate confound

**Done.**
- Health check of `experiments/2026-12_downstream-saint-small/outputs/` (status, one `version_0`, all epochs, finite
  losses, checkpoints, stderr): D_small_C 84/84 healthy, D_small_RC 84/84, D_small_RC_rnd 16/30 done and healthy
  (8 running, fr_rnd not started). One stuck small_C seed: `sc_d02__s4242` sits at val CE ~0.658 for ~20 epochs,
  best 0.6356 (other five ~0.620).
- Learning rates checked in the code and in the logged `lr-AdamW/*` series: every cell of both models uses
  `optimizer.lr=1e-3` (head and fresh parts) and `finetune.backbone_lr=1e-4` (parts loaded from `encoder_ckpt`). The
  aggregator is loaded only if the pretraining trained it (`load_aggregator: auto`): P0 did not, P1/P2 did. So the
  aggregator trains at 1e-3 in sc, ft_p0, fr_p0, ft_rnd_enc, fr_rnd and at 1e-4 in ft_p1, ft_p2, fr_p1, fr_p2,
  ft_rnd_all: the downstream comparison of P0 vs P1/P2 also changes the aggregator's lr by 10×.

**Numbers** (best val CE, D_small_RC_rnd_20261204_112705, 12-11, mean ± sd over seeds). The rnd pair loads random,
untrained weights, so only the aggregator's lr differs: ft_rnd_enc (aggregator 1e-3) 0.6188 ± 0.0007 (6) vs
ft_rnd_all (aggregator 1e-4) 0.6245 (2 finished; 4 running at 0.624-0.625); with dropout 0.6270 ± 0.0029 (6) vs
0.6999 (2). Same direction and size as the gaps read as pretraining effects (small_RC: ft_p0_d02 0.6125 vs ft_p1_d02
0.6568; fr_p0_d02 0.6698 vs fr_p1_d02 0.7360, fr_p2_d02 0.7638).

**Decisions (owner, 12-11).**
- Option 1 of three (vs a per-arm lr sweep, or keeping the numbers with a caveat): the aggregator trains at 1e-3 in
  every downstream arm; encoders stay at 1e-4 when loaded (frozen in the frozen arm). Rerun the cells that load an
  aggregator (ft_p1, ft_p2, fr_p1, fr_p2, ft_rnd_all, with and without dropout), small_RC and small_C.

**Open questions.**
- Owner's doubt, for the future: by choosing 1e-3 for the aggregator in all downstream tasks we focus on tagging
  performance. That is not entirely what we want: the effective-rank plots of ft_p0 show that with lr 1e-3 we lose
  a bit of what was learned in pretraining. A fair comparison of the downstream tagging is not the same thing as
  measuring how much of the pretrained representation survives fine-tuning.

- Owner chose schedule A: with `finetune.aggregator_lr` set the aggregator, loaded or not, has its own param group at
  that lr on the head's schedule from step 0 (no staged unfreeze); the loaded encoders keep backbone_lr and the
  unfreeze. `null` (default in every base) = the old groups, so old configs, runs and checkpoints are unchanged.
- Launched (owner's go, 12-11): `D_small_RC_alr3_20261211_113832` (10 cells × 6 seeds, packs 8755145–48) and
  `D_small_C_alr3_20261211_113836` (8 cells × 6, packs 8755149–52); cells = the old lines + `finetune.aggregator_lr=1e-3`,
  suffix `_alr3`. Code: working tree on top of 0a89f4f, with the aggregator_lr change staged, not committed.
- `use_class_weights: true` is now the default in every base (owner, 12-13; was `false` since the bases were made,
  every downstream cells line set `true` explicitly). Fine-tuning only (the pretraining never reads it). Runs that
  set it are unchanged; a run without it now gets the weighted CE (class_dict weights, e.g. [1.5, 1.5, 1.0, 4.0]).
  `tests/test_campaign_config.py` relied on the old default (it nulls `class_dict_path`): it now sets
  `use_class_weights=false` itself.
- Class weights checked at startup (owner, 12-13): `run.py: class_weights_from_config` raises a clear error, naming
  the fix, for `class_dict_path: null`, a missing file, no entry for `<global object>.<label>` (lists the keys
  found), or a number of weights different from the number of classes (before: TypeError / KeyError, or a failure
  only at the first training step). Tests in `tests/test_class_weights.py` + a run() test in test_campaign_config.

**Next.** Check the first epochs (`lr-AdamW/aggregator` = 1e-3, finite losses); when done, the alr3 cells vs the old
loaded-aggregator cells and vs ft_p0 / fr_p0, val CE curves + test rejections.

## 2026-12-13 → 12-14 — effective-rank plots, where the logged embeddings live, smaller_RC pretraining launched

**Done.**
- Effective rank vs epoch of the small_RC and small_C pretrainings (P0 / P1 / P2, mean ± standard error, damaged seeds
  thin and out of the mean): configs `experiments/2026-11_pretrain-saint-small/configs/erank_small_{RC,C}.yaml` for
  `scripts/paper_fig_pretrain.py` (no new code), CPU job 8847463, figures + `_last_epoch.csv` in that experiment's
  `plots/`.
- Where the three logged embeddings are taken (`encode_clean`, `modules/view_encoding.py`) and what limits their rank
  (the effective rank removes the mean first). Checked by building each model with random weights in float64:
  - `jets_embedding` = jet projector output; rank ≤ min(`global_encoder.proj_hidden`, `proj_out`). `proj_hidden: null`
    resolves to 2 × 16 × 2 features = 64, so small_RC's 128-wide jet embedding has at most 64 directions.
  - `tracks_embedding` = track projector output (per track); rank ≤ `constituents.tracks.proj_out` (`proj_hidden` 256).
  - `aggregator` = z_jet = [jet embedding | mean over the jet's tracks of LayerNorm(Linear(transformer(tracks)))]; width
    = jet `proj_out` + `aggregator.proj_dim`; rank ≤ jet limit + `proj_dim` − 1 (the LayerNorm's zero-sum condition):
    small_RC 64 + 127 = 191. A float32 rank check reads full rank (rounding noise); float64 is needed.
- `proj_hidden: 64` now explicit in `rowcol_concat_v1_small` and `rowcol_concat_v2_smaller` (owner; same value as null).
- smaller_RC final configs (owner): jet `proj_out` 32, track `proj_out` 128, aggregator `proj_dim` 64 (8 heads × 32 kept)
  → z_jet 96. Resolved-config diff against small_RC (same overrides): only these three keys. Since small_RC's launch,
  only fine-tuning code changed; for fine-tuning, `aggregator_lr: null` gives the old param groups and the class
  weights are the same ([1.5, 1.5, 1.0, 4.0]).
- New experiment `experiments/2026-12_pretrain-smaller-RC/` (README, `configs/P_smaller_RC.cells`, small_RC's cells
  unchanged apart from names; `@mem` 17 / 23 / 16 from small_RC's measured peaks). Checked: layout + campaign config
  tests 96 passed; one CPU step per cell, finite loss and gradients, P0 leaves the aggregator untouched.
- Launched (owner's go, 12-14 15:01, git 1e61537): stage `P_smaller_RC_20261214_150131`, 12 runs, packs 8866166–68
  (3 × 2 GPUs, two runs per card), `MAX_GPU_JOBS=9`.

**Decisions (owner).**
- smaller_RC widths as above; 40 epochs, the small_RC recipe unchanged (80 epochs considered, then dropped).
- One of the 10 GPU jobs stays free.

**Numbers** (last-epoch effective rank, healthy seeds, mean; P_small_RC_20261126_123135 / P_small_C_20261126_231531).
- small_RC P0 / P1 / P2: tracks 162 / 156 / 84 (limit 256), jet features 63 / 62 / 1.0 (limit 64), z_jet 158 (untrained
  aggregator) / 144 / 126 (limit 191).
- small_C: tracks 133 / 134 / 86, jet features 60 / 61 / 2.7, z_jet 146 (untrained) / 145 / 126.
- Track ranks of P0 / P1 still rising at epoch 40; the jet-feature embedding is full by epoch 3; P2 collapses it.
- smaller_RC: 2.35 M parameters (encoders 1.60, aggregator 0.73, head 0.02; small_RC 3.56 M).

**Open questions.**
- smaller_RC downstream: compare with the original D_small_RC cells (loaded aggregator at 1e-4) or the alr3 cells
  (aggregator 1e-3)? The cells must match the chosen reference; `encoder_ckpt` must point to P_smaller_RC.
- erank figures: the automatic y range hides P2's mean in the jet-feature panel; per-panel `ylim` [0, limit] would fix it.
- `effective_rank` exists twice with the same formula (`metrics/effective_rank.py`, `metrics/metrics.py`).

**Next.** Check the first epochs of `P_smaller_RC` (real GPU memory and s/epoch, finite losses); then the same erank
figure for smaller_RC next to small_RC's.

## 2026-12-14 (evening) — alr3 vs old small_C cells, smearing-robustness evaluation (steps 1–2)

**Done.**
- small_C, aggregator lr 1e-3 (`D_small_C_alr3_20261211_113836`, 48/48 completed) vs the old cells (aggregator 1e-4 when
  loaded, `D_small_C_20261204_112700`): best val CE table (Numbers) and epoch curves, mean ± std over 6 seeds,
  `plot_val_curves.py` with `configs/val_ce_alr3_small_C{,_d02}.yaml` of the downstream experiment, CPU job 8873011,
  `plots/D_small_C/val_ce_alr3{,_d02}.png`. The logged lr groups confirm the aggregator at 1e-3 on the head's schedule.
- New evaluation, `experiments/2026-12_smearing-robustness/`: one input feature smeared on the test sample, b-efficiency
  and light / c / τ rejection at the cuts fixed on the nominal sample.
  - Step 1 (committed e36c495): `src/fm4tag/analysis/perturbations.py` + `tests/test_perturbations.py` (20 tests).
  - Step 2: `scripts/smearing_robustness.py` (one pass per run: nominal + 14 smearings × 7 σ; one CSV per run),
    `tests/test_smearing_robustness.py` (8 tests), config `smearing_D_small_C.yaml`, `slurm/smearing_job.sh`
    (2 GPUs, half of the runs each, resumable). Tests: 28 passed; each test file catches three deliberate code breaks.
  - CPU smoke test on real data (`experiments/dev/2026-12-14_smearing-smoke`, job 8873299): runs end to end, nominal
    b-eff 0.699 / 0.769 / 0.849 at WP 70 / 77 / 85 (4096 jets).
  - GPU timing test (job 8873341) cancelled while pending (owner): the full job resumes per run and logs each run's
    time, so its first run gives the same number. Full job submitted at git 66256fd as 7 one-GPU jobs 8873831–37
    (owner: 1-GPU jobs, to start sooner; `--part i/7`, 12 runs and 14 h walltime each; first as 5 jobs, cancelled
    while pending, nobody queued behind them). 12 GPU jobs in total for a few hours: over the limit of 10, owner's OK
    (the two small_RC alr3 packs end ~01:00); slurm accepted the submissions.

**Decisions (owner).**
- Robustness study on the old small_C cells (D_small_C_20261204_112700, 14 cells × 6 seeds); the alr3 cells later.
- Cuts fixed on the nominal test sample (the simulation the tagger is calibrated on), applied to the smeared sample
  (the data it could not be tuned on); b-efficiency and rejections read there.
- σ ∈ {0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5}, full test set; fractions f_c 0.2, f_τ 0.05; WP 70 / 77 / 85.
- Rejections plotted absolute and relative to σ = 0, side by side; b-efficiency absolute; two blocks (without /
  with dropout); no GN2 curve.
- Smearing, changed from x(1 + σε) (Claude's proposal, owner's OK): log-normal x·exp(σε − σ²/2) for scale-like
  features (pT, the track uncertainties); additive x + σ·s_x·ε (s_x = train std) for zero-centred signed features
  (η, d0, z0 sin θ, Δφ, Δη, q/p, the significances); extra variants that smear d0 (z0 sin θ) and rescale its
  significance by the same x'/x (uncertainty unchanged). ε one per track / per jet, padding untouched; the noise
  depends on seed, batch and smearing only (same jets for every model, same ε for every σ).

**Numbers** (best val CE, mean ± std over 6 seeds, old → alr3, median best epoch in brackets).
- ft_p1 0.6256 ± 0.0004 (25) → 0.6293 ± 0.0009 (7.5); ft_p2 0.6456 ± 0.0020 (36) → 0.6612 ± 0.0005 (7);
  fr_p1 0.6409 ± 0.0006 → 0.6419 ± 0.0007; fr_p2 0.6663 ± 0.0003 → 0.6644 ± 0.0005.
- ft_p1_d02 0.6255 ± 0.0007 (48) → 0.6360 ± 0.0021 (15); ft_p2_d02 0.6536 ± 0.0010 → 0.6667 ± 0.0023;
  fr_p1_d02 0.7007 ± 0.0029 → 0.6944 ± 0.0013; fr_p2_d02 0.7365 ± 0.0016 → 0.7392 ± 0.0031.
- With the aggregator at 1e-3 every cell reaches its minimum near epoch 7 and then overfits (ft_p1_alr3: val CE
  0.630 → 0.805 at epoch 40, train 0.61 → 0.49), like sc and ft_p0; at 1e-4 the minimum comes later and lower in the
  fine-tuned cells. Same-lr ranking without dropout: sc 0.6204 < ft_p1 0.6293 < fr_p1 0.6419 < ft_p0 0.6441 <
  fr_p0 0.6547 < ft_p2 0.6612 < fr_p2 0.6644.

**Open questions.**
- The old cells' best checkpoints come from epochs 21–48 (p1/p2) vs ~7 (sc, p0): training stage may itself change
  robustness; the alr3 cells will show it.
- Light rejection can be inf at a fixed cut on few jets: the plots must handle it.

**Next.** First run's time per share (jets/s) and its outputs → step 3, the plot script.

## 2026-12-15 — smearing robustness: speed, plot script (step 3), first look at one seed per cell

**Done.**
- Speed (job 8873831, share 0/7, A40): 1055 s per run (1.86 M jets × 99 variants, 175 k jets/s), within 2 s for every
  cell; 3.5 h per share of 12 runs. At 09:00 only share 0 had started (05:41); 8873832–37 pending.
- Step 3: `scripts/plot_smearing_robustness.py` + `tests/test_plot_smearing_robustness.py` (6 tests) + config
  `experiments/2026-12_smearing-robustness/configs/plots_smearing_D_small_C.yaml` (texts drafted by Claude, for the
  owner to change). Per smearing and block (no dropout / dropout): rows WP 70 / 77 / 85, columns b-efficiency and
  light / c / τ rejection absolute and relative to σ = 0 (each run over its own nominal, then mean ± std); inf
  rejections become NaN; `summary.csv`. Owner, same day: σ ≤ 0.2 only (`sigma_max`; later restored to every σ), and one figure per block,
  WP and background (252 figures); then (owner) back to one figure per block and background,
  `<block>/<light|c|tau>/<smearing>.png`, 3 × 3: rows WP 70 / 77 / 85, columns b-efficiency / nominal | rejection |
  rejection / nominal (84 figures). The two ratio columns: ratio − 1 on symlog (linear within 1e-3), i.e. logarithmic
  in the distance from 1 on both sides (b-efficiency moves up for some smearings, down for others); y range fitted to
  the data, ticks at ratios from the config. Each ratio panel reaches at least 1 ± 1e-3 on the side(s) with data
  (`ratio_min_distance`): with jet η the changes are < 1e-3, the axis had no tick but 1 and zoomed into noise.
  Owner: keep these, and also the same figures with a linear y axis: `plots/D_small_C_linear/{nodrop,drop}/`
  (`configs/plots_smearing_D_small_{C,RC}_linear.yaml`, `ratio_scale: linear`, matplotlib's own ticks). Rendered on the first 12 runs (one seed per cell; no fr_p2, fr_p2_d02).
  Owner: a third type, the σ points equally spaced on the x axis, each tick labelled with its value (`x_axis: index`,
  `texts.sigma_tick`; the others `x_axis: value`), for both y styles: `plots/D_small_C_even/`,
  `plots/D_small_C_linear_even/` (`configs/plots_smearing_D_small_{C,RC}{,_linear}_even.yaml`); rendered on 19 runs.
  Owner: linear_even is the main format; the other three moved to `plots/alternative/` (configs' `out_dir` with
  them). Plus the main format without the frozen cells (sc, ft_p0–2 only): `plots/D_small_C_linear_even_no_frozen/`
  (`configs/plots_smearing_D_small_{C,RC}_linear_even_no_frozen.yaml`). Main and no-frozen rendered on 25 runs.
  Owner: both also with σ ≤ 0.1 only (`sigma_max: 0.1`): `plots/D_small_C_linear_even{,_no_frozen}_sigma_le_0.1/`
  (`configs/plots_smearing_D_small_{C,RC}_linear_even{,_no_frozen}_sigma_le_0.1.yaml`), 25 runs.
- Method deck for the owner's presentation (3 slides): `experiments/2026-12_smearing-robustness/slides/method.pptx`
  (+ Google 16:9 copy), built by `slides/make_method_deck.py`: the fixed-cut evaluation, the numerical smearings
  (equations, followers, shared ε), and a PROPOSAL for the categorical hit counts (hit migration ±1 with prob. p,
  hit loss −1 with prob. p, nested u < p, consistency followers) — not decided by the owner yet.

**Numbers** (preliminary, ONE seed per cell, share 0/7 at git 66256fd, WP 77, σ = 0.5).
- Jet pT smeared (log-normal): light rejection / nominal 0.45–0.71 for most cells; ft_p2 exactly 1.0000 (b-eff, light,
  c unchanged), also for η: ft_p2 does not use the jet features at all, as its collapsed jet-feature embedding
  (P2 erank 1–2.7) suggests. fr_p0_d02 and fr_p1_d02 also ~1.00 for pT. η: 0.98–1.00 for every cell.
- d0 significance smeared alone: from scratch loses the most (light rejection / nominal lowest, b-eff rises most);
  d0 with its significance: all cells fall together (light rejection ~0.3 of nominal at σ = 0.05).

**Open questions.**
- Insensitivity can mean the model ignores the feature (ft_p2 and the jet features): read robustness together with
  the nominal rejection.
- The additive σ is in units of the feature's train std; for d0 that std (0.55 mm) is set by the displaced-track
  tails, so σ = 0.05 is already large for prompt tracks. A per-feature σ scale may be needed.

**Decisions (owner).**
- small_RC is the main model of the project (small_C was chosen for this study on 12-14; the owner restated the
  focus on 12-15). The small_C shares run to the end; small_RC prepared meanwhile: `configs/smearing_D_small_RC.yaml`
  (stage `D_small_RC_20261202_120200`, 84 runs found in 14 arms, all 14 smearings resolved, batch a multiple of the
  512-jet chunk) and `configs/plots_smearing_D_small_RC.yaml`; CPU smoke test of small_RC (row attention) job
  8884488. Not submitted.

**Next.** small_RC smoke result → submit small_RC as 7 one-GPU shares when the small_C shares end (owner's go) →
figures with 6 seeds per cell; owner reviews the texts and the layout.
