"""Smearing of one input feature of a normalised batch, to measure how a trained tagger responds to mismodelled inputs.

The batch holds normalised features, ``(x - mean) / std``; the smearing is defined on the physical values, so each
smeared column is taken back to physical units, smeared, and normalised again.  Two modes:

  relative   x' = x * exp(sigma * eps - sigma^2 / 2)   log-normal: never changes the sign of x, E[x'] = x
  additive   x' = x + sigma * s * eps                  s = the feature's normalisation std

with ``eps ~ N(0, 1)``, one per track for a constituent feature and one per jet for a jet feature.  Features listed
as followers of the smeared one (e.g. a significance of it) are rescaled by the same ratio x'/x, so that their
relation to it is kept.  Padded constituents are left untouched.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch

MODES = ('relative', 'additive')


@dataclass(frozen=True)
class Smearing:
    """How one feature is smeared, and which features follow it.

    Attributes:
        name: label of this smearing in outputs and plots.
        obj: the object holding the feature: the global object or a constituent object.
        column: index of the smeared feature among the object's continuous inputs.
        mode: ``relative`` or ``additive`` (module docstring).
        followers: columns of the same object rescaled by the smeared feature's ratio x'/x.
    """

    name: str
    obj: str
    column: int
    mode: str
    followers: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(
                f'{self.name}: mode must be one of {MODES}, got {self.mode!r}'
            )
        if self.column in self.followers:
            raise ValueError(f'{self.name}: the smeared column cannot follow itself')


def continuous_names(variables: Mapping, obj: str, global_object: str) -> list[str]:
    """Names of an object's continuous inputs, in the order of the batch's columns."""
    inputs = variables[obj]['inputs']
    return list(inputs) if obj == global_object else list(inputs['continuous'])


def resolve_smearings(
    variables: Mapping, global_object: str, entries: Sequence[Mapping]
) -> list[Smearing]:
    """Smearings from config entries that name their features.

    Args:
        variables: the run's ``variables`` block (per object: ``inputs``, for constituents split in
            ``continuous`` / ``categorical``).
        global_object: name of the jet-level object.
        entries: each with ``object``, ``feature``, ``mode``, and optionally ``followers`` (feature names) and
            ``name`` (default: the feature's name).

    Returns:
        One :class:`Smearing` per entry, in order.

    Raises:
        KeyError: an unknown object, or a feature or follower that is not a continuous input of the object.
        ValueError: two entries with the same name, or an invalid mode.
    """
    out = []
    for entry in entries:
        obj = entry['object']
        if obj not in variables:
            raise KeyError(f'unknown object {obj!r}; known: {sorted(variables)}')
        names = continuous_names(variables, obj, global_object)
        missing = [
            f for f in [entry['feature'], *entry.get('followers', [])] if f not in names
        ]
        if missing:
            raise KeyError(
                f'{missing} not among the continuous inputs of {obj}: {names}'
            )
        out.append(
            Smearing(
                name=entry.get('name', entry['feature']),
                obj=obj,
                column=names.index(entry['feature']),
                mode=entry['mode'],
                followers=tuple(names.index(f) for f in entry.get('followers', [])),
            )
        )
    labels = [s.name for s in out]
    if len(set(labels)) != len(labels):
        raise ValueError(f'smearing names must be unique: {labels}')
    return out


def smear_batch(
    batch: dict,
    smearing: Smearing,
    sigma: float,
    norm: Mapping[str, Mapping[str, np.ndarray]],
    global_object: str,
    generator: torch.Generator,
) -> dict:
    """A copy of ``batch`` with one feature (and its followers) smeared.

    The noise is drawn on the CPU from ``generator`` and then moved to the batch's device, so the same generator
    state gives the same noise on any device and for any model: every model sees the same smeared jets.

    Args:
        batch: ``{'global': (B, F_g), 'constituents': {obj: {'continuous': (B, C, F), 'valid': (B, C), ...}}}``
            with normalised continuous features.  Not modified.
        smearing: what to smear.
        sigma: noise level, >= 0; 0 returns ``batch`` itself.
        norm: per object, ``mean`` and ``std`` arrays over its continuous inputs; an object without an entry is
            not normalised.
        global_object: name of the jet-level object, whose features are ``batch['global']``.
        generator: CPU generator of the noise.

    Returns:
        A shallow copy of ``batch`` whose smeared tensor is a new one; every other tensor is shared.

    Raises:
        ValueError: negative sigma.
    """
    if sigma < 0:
        raise ValueError(f'sigma must be >= 0, got {sigma}')
    if sigma == 0:
        return batch
    is_global = smearing.obj == global_object
    x_n = (
        batch['global']
        if is_global
        else batch['constituents'][smearing.obj]['continuous']
    )
    cols = [smearing.column, *smearing.followers]

    if smearing.obj in norm:
        mean = torch.as_tensor(
            np.asarray(norm[smearing.obj]['mean'])[cols],
            dtype=x_n.dtype,
            device=x_n.device,
        )
        std = torch.as_tensor(
            np.asarray(norm[smearing.obj]['std'])[cols],
            dtype=x_n.dtype,
            device=x_n.device,
        )
    else:
        mean = torch.zeros(len(cols), dtype=x_n.dtype, device=x_n.device)
        std = torch.ones(len(cols), dtype=x_n.dtype, device=x_n.device)

    eps = torch.randn(x_n.shape[:-1], generator=generator, dtype=torch.float32).to(
        x_n.device, x_n.dtype
    )
    raw = x_n[..., cols] * std + mean  # (..., 1 + n_followers), physical units
    x = raw[..., 0]
    if smearing.mode == 'relative':
        ratio = torch.exp(sigma * eps - sigma**2 / 2)
    else:
        x_new = x + sigma * std[0] * eps
        # a follower of a feature that is exactly 0 has no defined ratio: it is left as it is
        ratio = torch.where(x != 0, x_new / torch.where(x != 0, x, 1.0), 1.0)
    smeared = raw * ratio.unsqueeze(-1)
    if smearing.mode == 'additive':
        smeared[..., 0] = x_new
    smeared = (smeared - mean) / std

    if not is_global:  # padded tracks keep their values
        valid = batch['constituents'][smearing.obj]['valid'].unsqueeze(-1)
        smeared = torch.where(valid, smeared, x_n[..., cols])
    out_tensor = x_n.clone()
    out_tensor[..., cols] = smeared

    out = {
        **batch,
        'constituents': {k: dict(v) for k, v in batch['constituents'].items()},
    }
    if is_global:
        out['global'] = out_tensor
    else:
        out['constituents'][smearing.obj]['continuous'] = out_tensor
    return out
