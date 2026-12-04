"""A trained model's clean embeddings split by jet flavour, their metrics and their storage
(used by scripts/label_embeddings.py).

Choices that change the numbers:
- The forward runs on the file's own mixed batches and the jets are split by flavour afterwards: the row attention
  mixes each jet with the other jets of its chunk, so a batch of b-jets only would change every embedding.
- Every group holds the same number of rows: the effective rank grows with the number of samples.
- A track takes the flavour of its jet.
- Uniformity over ALL pairs of a group (:func:`uniformity_all_pairs`), not the random 4096 rows of
  ``fm4tag.metrics.uniformity``; :func:`callback_metrics` keeps the training callback's definitions for the check
  against the logged values.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
from fm4tag.metrics import compute_metric, effective_rank  # noqa: E402

METRICS = ('effective_rank', 'uniformity')


def row_labels(
    batch: dict, names: list[str], constituent_objects: list[str]
) -> dict[str, torch.Tensor]:
    """The flavour of every row of every embedding.

    A constituent embedding is packed jet-major over the valid slots (as ``encode_clean`` builds it), so its rows
    take their jet's label repeated by the jet's number of valid constituents.
    """
    jet = batch['label']
    labels = {}
    for name in names:
        obj = name.removesuffix('_embedding')
        if obj in constituent_objects:
            labels[name] = jet.repeat_interleave(
                batch['constituents'][obj]['valid'].sum(1)
            )
        else:
            labels[name] = jet
    return labels


def fill(store: dict, out: dict, labels: dict, groups: dict, n: int) -> None:
    """Append each embedding's rows to its groups (label code, ``None`` = every row) until each holds ``n``."""
    for name, chunks_by_group in store.items():
        z = out[name]
        for group, code in groups.items():
            chunks = chunks_by_group[group]
            have = sum(c.size(0) for c in chunks)
            if have >= n:
                continue
            rows = z if code is None else z[labels[name] == code]
            if rows.size(0):
                chunks.append(rows[: n - have].float().cpu())


def to_device(batch: dict, device: torch.device) -> dict:
    return {
        'label': batch['label'].to(device, non_blocking=True),
        'global': batch['global'].to(device, non_blocking=True),
        'constituents': {
            obj: {k: v.to(device, non_blocking=True) for k, v in fields.items()}
            for obj, fields in batch['constituents'].items()
        },
    }


@torch.inference_mode()
def collect(
    module: torch.nn.Module,
    batches,
    names: list[str],
    constituent_objects: list[str],
    groups: dict,
    n: int,
    device: torch.device,
    precision: str,
) -> dict[str, dict[str, torch.Tensor]]:
    """``{embedding: {group: (n, d) float32 on CPU}}`` from the module's clean forward over ``batches``, in order.

    Raises:
        ValueError: an embedding missing from the forward, or a group with fewer than ``n`` rows in the data.
    """
    store = {name: {group: [] for group in groups} for name in names}
    autocast = torch.autocast(
        device.type,
        dtype=torch.bfloat16,
        enabled=(precision == 'bf16' and device.type == 'cuda'),
    )
    for batch in batches:
        batch = to_device(batch, device)
        with autocast:
            out = module(batch)
        missing = set(names) - set(out)
        if missing:
            raise ValueError(
                f'embeddings {sorted(missing)} not returned by the forward; it gives {sorted(out)}'
            )
        fill(store, out, row_labels(batch, names, constituent_objects), groups, n)
        if all(
            sum(c.size(0) for c in chunks) >= n
            for by_group in store.values()
            for chunks in by_group.values()
        ):
            break
    result = {name: {g: torch.cat(c) if c else torch.empty(0) for g, c in by_group.items()} for name, by_group in store.items()}  # fmt: skip
    for name, by_group in result.items():
        for group, z in by_group.items():
            if z.size(0) < n:
                raise ValueError(
                    f'{name}/{group}: only {z.size(0)} of {n} rows in the data'
                )
    return result


@torch.no_grad()
def uniformity_all_pairs(z: torch.Tensor, t: float = 2.0, block: int = 4096) -> float:
    """``log mean exp(-t ||x_i - x_j||^2)`` over all pairs ``i != j`` of the L2-normalised rows (Wang & Isola).

    The same quantity as ``fm4tag.metrics.uniformity`` without its 4096-row subsample.  Rows are taken ``block`` at a
    time, so memory stays ``block x n`` instead of the ``n^2 / 2`` distances ``pdist`` would hold.
    """
    x = F.normalize(z.float(), dim=-1)
    n = x.size(0)
    total = torch.zeros((), dtype=torch.float64, device=x.device)
    for start in range(0, n, block):
        xb = x[start : start + block]
        sq = (2 - 2 * xb @ x.T).clamp_min(0)  # unit rows: ||a - b||^2 = 2 - 2 a.b
        kernel = torch.exp(-t * sq)
        rows = torch.arange(xb.size(0), device=x.device)
        kernel[rows, start + rows] = 0  # the pairs i == j
        total += kernel.sum(dtype=torch.float64)
    return float(torch.log(total / (n * (n - 1))))


def group_metrics(z: torch.Tensor, device: torch.device) -> dict[str, float]:
    """Effective rank and all-pairs uniformity of one ``(n, d)`` group, in exact float32 matmuls (no TF32)."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    try:
        z = z.to(device)
        return {
            'effective_rank': float(effective_rank(z)),
            'uniformity': uniformity_all_pairs(z),
        }
    finally:
        torch.set_float32_matmul_precision(previous)


def callback_metrics(z: torch.Tensor, seed: int) -> dict[str, float]:
    """The training callback's definitions (uniformity on a random 4096 rows, drawn here from ``seed``)."""
    torch.manual_seed(seed)
    return {metric: float(compute_metric(metric, z.float())) for metric in METRICS}


def save_run(npz_path: Path, emb: dict, meta: dict) -> None:
    """npz first, yaml last: the yaml marks a finished run."""
    arrays = {}
    for name, by_group in emb.items():
        for group, z in by_group.items():
            with np.errstate(over='ignore'):  # an overflow is reported just below
                a = z.numpy().astype(np.float16)
            if not np.isfinite(a).all():
                raise ValueError(
                    f'{name}/{group}: non-finite values after the float16 cast'
                )
            arrays[f'{name}/{group}'] = a
    tmp = npz_path.with_suffix('.tmp.npz')
    np.savez(tmp, **arrays)
    tmp.rename(npz_path)
    npz_path.with_suffix('.yaml').write_text(yaml.safe_dump(meta, sort_keys=False))


def load_run(npz_path: Path) -> dict[str, dict[str, np.ndarray]]:
    """``{embedding: {group: (n, d) float16}}`` as written by :func:`save_run`."""
    emb: dict[str, dict[str, np.ndarray]] = {}
    with np.load(npz_path) as f:
        for key in f.files:
            name, group = key.split('/')
            emb.setdefault(name, {})[group] = f[key]
    return emb
