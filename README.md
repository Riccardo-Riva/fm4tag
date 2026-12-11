# FM4tag

Foundation-model-based transfer learning for particle jet flavour tagging in
high-energy physics. FM4tag pretrains transformer encoders on jet data with a
multi-view contrastive + denoising self-supervised objective, then fine-tunes
them (encoders + aggregator + classifier head) for flavour tagging.

```
            per-object encoders          shared aggregator        head
jets    ──► GlobalTransformerEncoder ─┐
tracks  ──► Encoder (col/row/rowcol) ─┤─► TransformerAggregator ─► MLP ─► logits
(other) ──► Encoder ...              ─┘        z_jet (B, D)
```

- **Pretraining** (`PretrainModule`): per-object contrastive loss on
  projections, categorical/continuous denoising reconstruction, and a
  jet-level contrastive loss on the aggregator output.
- **Fine-tuning** (`FinetuneModule`): cross-entropy on the head (+ optional
  jet-contrastive term), reusing pretrained encoder/aggregator weights, or
  trained from scratch.

Everything — data, architecture, augmentations, optimiser, Lightning trainer,
Optuna HPO — is driven by Hydra configs: one base config per model
([`default.yaml`](src/fm4tag/configs/default.yaml) = normal_RC, i.e. model B;
[`saint_normal_C.yaml`](src/fm4tag/configs/saint_normal_C.yaml),
[`saint_small_RC.yaml`](src/fm4tag/configs/saint_small_RC.yaml),
[`saint_small_C.yaml`](src/fm4tag/configs/saint_small_C.yaml),
[`saint_smaller_RC.yaml`](src/fm4tag/configs/saint_smaller_RC.yaml)) built from the
config groups in [`configs/`](src/fm4tag/configs) (data, arm, encoder,
aggregator, head, views, callbacks, logger, hpo), overridable on the command
line.

## Quick start

```bash
uv sync                          # creates .venv from pyproject.toml / uv.lock
source .venv/bin/activate
pytest -m "not ddp" -q           # quick check (DDP tests: pytest tests/ddp)

fm4tag arm=pretrain                                     # pretrain (model B)
fm4tag arm=finetune \
    encoder_ckpt=outputs/.../checkpoints/best.ckpt      # finetune from a checkpoint
fm4tag arm=scratch                                      # train from scratch
fm4tag --config-name=saint_small_RC arm=scratch         # another model

fm4tag-eval --config-name=my_config ckpt_path=outputs/.../best.ckpt   # representation quality
fm4tag-hpo hpo.n_trials=50                                            # Optuna sweep
```

See [docs/usage.md](docs/usage.md) for the full guide (data format, config
sections, checkpoint knobs, logging conventions, HPO, gotchas).

## Project layout

| Path | Contents |
|---|---|
| [src/fm4tag/](src/fm4tag) | Library: datamodules/datasets, encoders/aggregator/heads, losses, augmentations, callbacks, the Hydra `runner`, and configs |
| [scripts/](scripts) | Standalone analysis scripts (ROC comparisons vs. reference taggers, f_c/f_tau working-point search, permutation importance, timing/profiling) and their YAML configs |
| [slurm/](slurm) | Generic cluster tools: the pack launcher `ssl_pack.sh` (+ `pack_gpu.sh`, `pack_worker.sh`, `gpu_preflight.sh`), batch-size sweeps, test-set inference (ROC, test metrics), CPU plot jobs, test-suite jobs |
| [experiments/](experiments) | One folder per experiment: README (question, model, methods, results), cells files, its own launchers, outputs, plots |
| [notebooks/](notebooks) | Interactive exploration and plotting |
| [tests/](tests) | Unit tests + `tests/ddp/` (CPU, gloo-backend DDP correctness tests) |
| [docs/](docs) | Usage guide, encoder data-flow, GPU packing, parameter-scan guide, repository inspection log |

## Documentation

- [docs/usage.md](docs/usage.md) — full usage guide: data format, config
  reference, running pretrain/finetune/eval/HPO, logging conventions, known
  gotchas.
- [docs/encoder_dataflow.md](docs/encoder_dataflow.md) — how a per-object
  encoder turns raw features into tokens, embeddings, and reconstructions
  (col / row / rowcol backbones).
- [docs/gpu_packing.md](docs/gpu_packing.md) — how `slurm/ssl_pack.sh` runs a
  cells file as 1-GPU trainings inside 2-GPU jobs, and several per card.
- [docs/param_scan_guide.md](docs/param_scan_guide.md) — running seed-repeated
  hyperparameter scans on Slurm and plotting the results.
- [experiments/README.md](experiments/README.md) — the index of experiments.
- [DIARY.md](DIARY.md) — plan, decision log and progress, one entry per session.
- [experiments/2026-10_ssl-campaign/notes/ssl_campaign.md](experiments/2026-10_ssl-campaign/notes/ssl_campaign.md) — the SSL campaign: does contrastive
  pretraining of the SAINT-like encoders help? Tests, setup, stages, plots.
- [tests/README.md](tests/README.md) — running the DDP test suite and what
  each test guards against.

## Requirements

Python >= 3.13, managed with [uv](https://docs.astral.sh/uv/). Key
dependencies: PyTorch Lightning, Hydra/OmegaConf, Optuna, h5py, wandb,
[puma-hep](https://github.com/umami-hep/puma) for ATLAS-style plots.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
