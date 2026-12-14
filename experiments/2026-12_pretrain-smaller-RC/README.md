# P0 / P1 / P2 pretrainings of smaller_RC (2026-12-14 →)

**Status:** running (stage `P_smaller_RC_20261214_150131`, packs 8866166–68, submitted 2026-12-14 15:01)

## Question
Does a narrower latent representation change what contrastive pretraining learns? smaller_RC is small_RC with
narrower track, aggregator and global-jet embeddings; its pretrainings are compared with small_RC's
(`2026-11_pretrain-saint-small`, stage `P_small_RC_20261126_123135`), and later downstream.

## Data
`data_parallel_preprocess_251112_152051`, the pretrain split (39.68 M jets, labels unused); validation on the val split
(1.86 M). Same as `2026-11_pretrain-saint-small`.

## Model
Base `saint_smaller_RC`: encoder `rowcol_concat_v2_smaller`, aggregator `transformer_v2_smaller`, head `mlp_v1_small`.
Same encoder backbone as small_RC (token width 16, RowCol depth 2, 4 row heads for the tracks, chunk 512, QK RMS-norm);
the widths of the embeddings whose effective rank is logged change:

| Embedding (logged name) | small_RC width / rank cap | smaller_RC width / rank cap | Config keys |
|---|---|---|---|
| jet features (`jets_embedding`) | 128 / 64 | 32 / 32 | `global_encoder.proj_out` (`proj_hidden` 64 in both) |
| tracks (`tracks_embedding`) | 256 / 256 | 128 / 128 | `constituents.tracks.proj_out` (`proj_hidden` 256 in both) |
| global jet (`aggregator`, z_jet) | 256 / 191 | 96 / 95 | jet `proj_out` + `aggregator.proj_dim` (128 → 64) |

Rank cap: the largest possible rank after mean removal (as the effective-rank metric computes it): the jet projector's
output is a linear map of its 64 hidden units, so its cap is min(64, `proj_out`), and the per-track LayerNorm before the pool removes one direction of
the `proj_dim` block. The aggregator transformer runs at the track width (128; small_RC 256), 8 heads × 32 in both.
Parameters (fine-tuning model): encoders 1.60 M, aggregator 0.73 M, head 0.02 M, 2.35 M in total (small_RC 3.56 M).

## Training methods
small_RC's pretraining recipe, unchanged (40 epochs):
- P0: per-object contrastive (InfoNCE, T 0.1) between a CutMix + Mixup view (noise λ 0.4) and the clean pass, on the
  track and jet-feature embeddings; the aggregator is not trained.
- P1: P0 + jet-level contrastive (weight 1.0, T 0.1) on the aggregator output.
- P2: jet-level contrastive only.
- Batch 12800, AdamW lr 1e-3, gradient-norm clipping 1.0, no dropout; WSD: warmup 2 epochs, constant, linear decay
  over epochs 32–40 (20 %); no early stopping; downstream loads `last.ckpt`.
- Seeds 42, 424, 4242, 42424.

## Stages and configs
| Stage | What |
|---|---|
| `P_smaller_RC_20261214_150131` | `configs/P_smaller_RC.cells`, `CONFIG=saint_smaller_RC`, 12 runs, 3 packs × 2 GPUs, two runs per card |

Launch command (run 2026-12-14 15:01):

    CONFIG=saint_smaller_RC MAX_EPOCHS=40 SEEDS="42 424 4242 42424" WALLTIME=7-00:00:00 EST_SECONDS_PER_EPOCH=13300 \
    GPU_NODE=gpu-L40S-open,gpu-A40 STAGE=P_smaller_RC PACKS=3 SLOTS_PER_GPU=2 GPU_BUDGET_GIB=40 MEM_PER_GPU_GB=48 MAX_GPU_JOBS=9 \
    CELLS=experiments/2026-12_pretrain-smaller-RC/configs/P_smaller_RC.cells bash slurm/ssl_pack.sh

Timing: small_RC two per card took 3680 / 4310 / 3340 s per epoch (P0 / P1 / P2) on L40S, 41–48 h for 40 epochs;
the A40 is ~1.5× slower. `MAX_GPU_JOBS=9`: one of the 10 GPU jobs stays free (owner).

## Results
None yet.

## Folder layout
| Folder | Content | In git |
|---|---|---|
| `configs/` | cells files and the YAML configs of the plot / analysis scripts | yes |
| `outputs/` | run folders (`<STAGE>_<timestamp>/<cell>/seed_<s>/`) and logs | no |
| `plots/` | figures and metric tables | no |

## Related experiments
`2026-11_pretrain-saint-small` (small_RC / small_C pretrainings, the reference; erank plots
`plots/erank_small_RC.png`, `plots/erank_small_C.png`).
