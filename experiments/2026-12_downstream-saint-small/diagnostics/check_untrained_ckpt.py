"""Check that a learning-rate-0 pretraining checkpoint holds the untrained weights.

Three checks on the encoder and aggregator weights (the parts a downstream run loads):

1. two runs with the same seed and lr 0, one and three training batches, have bit-identical weights: the training
   steps moved nothing;
2. the optimiser of the first run did receive gradients (some non-zero AdamW first moments), so check 1 is not
   passed trivially by a run that never stepped;
3. the weights equal the model built from the same config and seed with no training at all.

Exits with an error if any check fails.

Usage::

    python check_untrained_ckpt.py --run-a <dir> --run-b <dir> --config-name saint_small_RC -- <overrides...>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import lightning as L
import torch
from hydra import compose, initialize_config_dir

from fm4tag.configs import __path__ as config_path
from fm4tag.utils.model_builders import build_aggregator, build_encoders

PARTS = ('encoders.', 'aggregator.')


def last_ckpt(run_dir: Path) -> Path:
    """The single ``last.ckpt`` under a run directory."""
    found = sorted(run_dir.glob('*/version_*/checkpoints/last.ckpt'))
    if len(found) != 1:
        raise SystemExit(f'expected one last.ckpt under {run_dir}, found {found}')
    return found[0]


def loaded_weights(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The encoder and aggregator entries of a state dict."""
    return {k: v for k, v in state.items() if k.startswith(PARTS)}


def max_abs_diff(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> float:
    """Largest absolute difference over all entries; inf if the keys or shapes differ."""
    if a.keys() != b.keys() or any(a[k].shape != b[k].shape for k in a):
        return float('inf')
    return max((a[k].float() - b[k].float()).abs().max().item() for k in a)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--run-a', type=Path, required=True, help='run with 1 batch')
    parser.add_argument('--run-b', type=Path, required=True, help='run with 3 batches')
    parser.add_argument('--config-name', required=True)
    parser.add_argument('overrides', nargs='*', help="the runs' Hydra overrides")
    args = parser.parse_args()

    ckpt_a = torch.load(last_ckpt(args.run_a), map_location='cpu', weights_only=False)
    ckpt_b = torch.load(last_ckpt(args.run_b), map_location='cpu', weights_only=False)
    w_a = loaded_weights(ckpt_a['state_dict'])
    w_b = loaded_weights(ckpt_b['state_dict'])
    n_params = sum(v.numel() for v in w_a.values())
    print(
        f'checkpoint A: {last_ckpt(args.run_a)}  (global step {ckpt_a["global_step"]})'
    )
    print(
        f'checkpoint B: {last_ckpt(args.run_b)}  (global step {ckpt_b["global_step"]})'
    )
    print(f'{len(w_a)} encoder + aggregator tensors, {n_params:,} numbers')

    failed = []

    diff_ab = max_abs_diff(w_a, w_b)
    print(f'1. A vs B (1 vs 3 steps at lr 0): max |diff| = {diff_ab}')
    if diff_ab != 0.0:
        failed.append('1')

    moments = [
        s['exp_avg']
        for s in ckpt_a['optimizer_states'][0]['state'].values()
        if 'exp_avg' in s
    ]
    n_nonzero = sum(bool(m.abs().max() > 0) for m in moments)
    print(
        f'2. optimiser of A: {n_nonzero} of {len(moments)} parameters with non-zero first moment'
    )
    if n_nonzero == 0:
        failed.append('2')

    with initialize_config_dir(config_dir=str(config_path[0]), version_base=None):
        cfg = compose(config_name=args.config_name, overrides=args.overrides)
    torch.set_float32_matmul_precision(cfg.get('float32_matmul_precision', 'high'))
    L.seed_everything(cfg.seed, workers=True)
    encoders = build_encoders(cfg)
    aggregator = build_aggregator(cfg, encoders)
    built = {f'encoders.{k}': v for k, v in encoders.state_dict().items()}
    built |= {f'aggregator.{k}': v for k, v in aggregator.state_dict().items()}
    diff_init = max_abs_diff(w_a, built)
    print(
        f'3. A vs the model built with seed {cfg.seed}, untrained: max |diff| = {diff_init}'
    )
    if diff_init != 0.0:
        failed.append('3')

    if failed:
        raise SystemExit(f'FAILED check(s): {", ".join(failed)}')
    print('all checks passed: checkpoint A holds the untrained weights')


if __name__ == '__main__':
    main()
