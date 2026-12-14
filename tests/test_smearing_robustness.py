"""scripts/smearing_robustness.py: discriminant, one-pass smeared inference with shared noise, fixed-cut metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from ftag.utils import calculate_rejection

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import roc_comparison as rc  # noqa: E402
import smearing_robustness as sr  # noqa: E402

from fm4tag.analysis.perturbations import Smearing  # noqa: E402

FRACTIONS = {'c': 0.2, 'tau': 0.05}
NORM = {'jets': {'mean': np.array([50.0, 0.0]), 'std': np.array([20.0, 1.0])},
        'tracks': {'mean': np.array([0.0, 1.0]), 'std': np.array([0.5, 2.0])}}  # fmt: skip
D0 = Smearing('d0', 'tracks', 0, 'additive')
PT = Smearing('pt', 'jets', 0, 'relative')


def batches(n_batches: int = 3, size: int = 64, seed: int = 0) -> list[dict]:
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n_batches):
        valid = torch.rand(size, 5, generator=g) > 0.3
        cont = torch.randn(size, 5, 2, generator=g)
        cont[~valid] = float('nan')
        out.append(
            {
                'global': torch.randn(size, 2, generator=g),
                'constituents': {'tracks': {'continuous': cont, 'valid': valid}},
            }
        )
    return out


class Toy(torch.nn.Module):
    """Softmax of a linear map of the jet features and the mean over valid tracks; records what it was given."""

    def __init__(self, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.lin = torch.nn.Linear(4, 4)
        self.seen: list[torch.Tensor] = []

    def predict_step(self, batch, _idx):
        t = batch['constituents']['tracks']
        self.seen.append(t['continuous'].clone())
        x = torch.nan_to_num(t['continuous']) * t['valid'].unsqueeze(-1)
        feats = torch.cat(
            [batch['global'], x.sum(1) / t['valid'].sum(1, keepdim=True).clamp(min=1)],
            -1,
        )
        return torch.softmax(self.lin(feats), -1)


def run(module, smearings=(D0, PT), sigmas=(0.1, 0.3), data=None):
    return sr.smeared_discriminants(
        module,
        data or batches(),
        list(smearings),
        list(sigmas),
        NORM,
        'jets',
        FRACTIONS,
        torch.device('cpu'),
        11,
    )


def test_b_discriminant_matches_the_numpy_one():
    probs = torch.softmax(torch.randn(500, 4), -1)
    expected = rc.discriminant(
        {f: probs[:, i].numpy() for i, f in enumerate(rc.FLAVOURS)}, 'b', FRACTIONS
    )
    np.testing.assert_allclose(
        sr.b_discriminant(probs, FRACTIONS).numpy(), expected, rtol=1e-5, atol=1e-6
    )


def test_noise_seed_depends_on_batch_and_smearing():
    seeds = {sr.noise_seed(11, b, s) for b in range(3) for s in range(3)}
    assert len(seeds) == 9
    assert sr.noise_seed(11, 1, 2) == sr.noise_seed(11, 1, 2)


def test_every_variant_covers_every_jet_and_nominal_is_the_plain_output():
    module = Toy()
    data = batches()
    discs = run(module, data=data)
    assert set(discs) == {
        (sr.NOMINAL, 0.0),
        ('d0', 0.1),
        ('d0', 0.3),
        ('pt', 0.1),
        ('pt', 0.3),
    }
    assert all(len(d) == 3 * 64 for d in discs.values())
    with torch.no_grad():
        direct = np.concatenate(
            [
                sr.b_discriminant(Toy().predict_step(b, 0), FRACTIONS).numpy()
                for b in data
            ]
        )
    np.testing.assert_allclose(discs[(sr.NOMINAL, 0.0)], direct)
    assert all(np.isfinite(d).all() for d in discs.values())
    assert not np.allclose(discs[('d0', 0.3)], discs[(sr.NOMINAL, 0.0)])


def test_same_config_gives_the_same_discriminants():
    a, b = run(Toy()), run(Toy())
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


def test_the_same_noise_is_scaled_to_every_sigma():
    """Additive smearing of d0: (x_sigma - x_nominal) / sigma is the same eps for both sigmas."""
    module = Toy()
    run(module, smearings=(D0,), sigmas=(0.1, 0.3), data=batches(n_batches=1))
    nominal, s1, s3 = (
        module.seen
    )  # forward order: nominal, then the sigmas of the one smearing
    valid = ~torch.isnan(nominal[..., 0])
    eps1 = (s1[..., 0] - nominal[..., 0])[valid] / 0.1
    eps3 = (s3[..., 0] - nominal[..., 0])[valid] / 0.3
    torch.testing.assert_close(eps1, eps3, rtol=1e-3, atol=1e-4)


def test_two_models_see_the_same_smeared_jets():
    m1, m2 = Toy(seed=0), Toy(seed=1)
    run(m1)
    run(m2)
    for a, b in zip(m1.seen, m2.seen):
        torch.testing.assert_close(a, b, equal_nan=True)


@pytest.fixture
def synthetic():
    rng = np.random.default_rng(0)
    n = 40000
    truth = rng.choice(['b', 'c', 'u', 'tau'], size=n, p=[0.3, 0.2, 0.4, 0.1])
    nominal = np.where(truth == 'b', rng.normal(3, 1.5, n), rng.normal(0, 1.5, n))
    masks = {f: truth == f for f in rc.FLAVOURS}
    discs = {
        (sr.NOMINAL, 0.0): nominal,
        ('same', 0.1): nominal.copy(),
        ('up', 0.1): nominal + 0.5,
    }
    return discs, masks


def test_fixed_cuts_are_set_on_the_nominal_sample(synthetic):
    discs, masks = synthetic
    wps = [0.7, 0.85]
    df = sr.fixed_cut_metrics(discs, masks, wps)
    assert len(df) == 2 * 2 * 2  # smearings x wps x (sigma 0 + one sigma)
    nominal = df[df.sigma == 0.0]
    for wp in wps:
        rows = nominal[nominal.wp == wp]
        assert rows.b_eff.to_numpy() == pytest.approx(wp, abs=2e-4)
        expected = calculate_rejection(
            discs[(sr.NOMINAL, 0.0)][masks['b']],
            discs[(sr.NOMINAL, 0.0)][masks['u']],
            wp,
        )
        assert rows.u_rej.to_numpy() == pytest.approx(expected, rel=1e-3)
    same = df[df.smearing == 'same'].set_index(['wp', 'sigma'])
    assert (
        same.loc[(0.7, 0.1)]
        .drop('smearing')
        .equals(same.loc[(0.7, 0.0)].drop('smearing'))
    )


def test_a_shifted_discriminant_moves_efficiency_and_rejection_at_the_fixed_cut(
    synthetic,
):
    discs, masks = synthetic
    df = sr.fixed_cut_metrics(discs, masks, [0.7]).set_index(['smearing', 'sigma'])
    nominal, up = df.loc[('up', 0.0)], df.loc[('up', 0.1)]
    assert up.cut == nominal.cut
    assert up.b_eff > nominal.b_eff + 0.05
    for bkg in ('u', 'c', 'tau'):
        assert up[f'{bkg}_rej'] < nominal[f'{bkg}_rej']
