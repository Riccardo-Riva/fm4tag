"""fm4tag.analysis.perturbations: smearing of one feature of a normalised batch, checked in physical units."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from fm4tag.analysis.perturbations import Smearing, resolve_smearings, smear_batch

VARIABLES = {
    'jets': {'inputs': ['pt', 'eta']},
    'tracks': {'inputs': {'continuous': ['d0', 'sig', 'unc'], 'categorical': ['hits']}},
}
NORM = {
    'jets': {'mean': np.array([50.0, 0.0]), 'std': np.array([20.0, 1.2])},
    'tracks': {'mean': np.array([0.0, 2.0, 0.5]), 'std': np.array([0.5, 8.0, 0.2])},
}
B, C = 4000, 6


def gen(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def make_batch(seed: int = 1) -> dict:
    """Physical values with a known relation: sig = d0 / unc; the last two track slots are padding, filled with a
    finite sentinel (the files use NaN) so that a smeared padding slot would show."""
    rng = np.random.default_rng(seed)
    pt = rng.uniform(20, 250, B)
    eta = rng.uniform(-2.5, 2.5, B)
    d0 = rng.normal(0, 0.5, (B, C))
    unc = rng.uniform(0.1, 1.0, (B, C))
    tracks = np.stack([d0, d0 / unc, unc], -1)
    valid = np.ones((B, C), dtype=bool)
    valid[:, -2:] = False
    tracks[~valid] = 3.0
    jets = np.stack([pt, eta], -1)
    return {
        'label': torch.zeros(B, dtype=torch.long),
        'global': torch.tensor(
            (jets - NORM['jets']['mean']) / NORM['jets']['std'], dtype=torch.float32
        ),
        'constituents': {
            'tracks': {
                'continuous': torch.tensor(
                    (tracks - NORM['tracks']['mean']) / NORM['tracks']['std'],
                    dtype=torch.float32,
                ),
                'categorical': torch.zeros(B, C, 1, dtype=torch.long),
                'valid': torch.tensor(valid),
            }
        },
    }


def raw_tracks(batch: dict) -> torch.Tensor:
    t = batch['constituents']['tracks']['continuous'].double()
    return t * torch.tensor(NORM['tracks']['std']) + torch.tensor(
        NORM['tracks']['mean']
    )


def raw_jets(batch: dict) -> torch.Tensor:
    return batch['global'].double() * torch.tensor(NORM['jets']['std']) + torch.tensor(
        NORM['jets']['mean']
    )


D0_REL = Smearing('d0', 'tracks', 0, 'relative')
D0_ADD = Smearing('d0', 'tracks', 0, 'additive')


def test_sigma_zero_returns_the_batch():
    batch = make_batch()
    assert smear_batch(batch, D0_ADD, 0.0, NORM, 'jets', gen()) is batch


def test_negative_sigma_raises():
    with pytest.raises(ValueError):
        smear_batch(make_batch(), D0_ADD, -0.1, NORM, 'jets', gen())


@pytest.mark.parametrize(
    'smearing', [D0_REL, D0_ADD, Smearing('pt', 'jets', 0, 'relative')]
)
def test_only_the_smeared_column_changes_and_input_is_not_modified(smearing):
    batch = make_batch()
    before = {
        'global': batch['global'].clone(),
        'tracks': batch['constituents']['tracks']['continuous'].clone(),
    }
    out = smear_batch(batch, smearing, 0.3, NORM, 'jets', gen())
    torch.testing.assert_close(batch['global'], before['global'], equal_nan=True)
    torch.testing.assert_close(
        batch['constituents']['tracks']['continuous'], before['tracks'], equal_nan=True
    )

    new = (
        out['global']
        if smearing.obj == 'jets'
        else out['constituents']['tracks']['continuous']
    )
    old = before['global'] if smearing.obj == 'jets' else before['tracks']
    other = [c for c in range(old.shape[-1]) if c != smearing.column]
    torch.testing.assert_close(new[..., other], old[..., other], equal_nan=True)
    valid = batch['constituents']['tracks']['valid']
    changed = new[..., smearing.column] != old[..., smearing.column]
    if smearing.obj == 'tracks':
        assert changed[valid].float().mean() > 0.99
        assert torch.equal(new[~valid], old[~valid])  # padding untouched
    else:
        assert changed.float().mean() > 0.99
    # the other object and the labels are shared, not copied
    if smearing.obj == 'tracks':
        assert out['global'] is batch['global']
    assert out['label'] is batch['label']
    assert new.dtype == old.dtype


def test_relative_is_lognormal_with_unit_mean_and_never_flips_sign():
    batch = make_batch()
    sigma = 0.8  # large enough that 1 + sigma * eps would often be negative
    out = smear_batch(batch, D0_REL, sigma, NORM, 'jets', gen())
    valid = batch['constituents']['tracks']['valid']
    ratio = (raw_tracks(out)[..., 0] / raw_tracks(batch)[..., 0])[valid]
    assert (ratio > 0).all()
    assert ratio.log().std().item() == pytest.approx(sigma, rel=0.03)
    assert ratio.mean().item() == pytest.approx(1.0, abs=0.03)


def test_additive_noise_is_sigma_times_the_norm_std():
    batch = make_batch()
    sigma = 0.2
    out = smear_batch(batch, D0_ADD, sigma, NORM, 'jets', gen())
    valid = batch['constituents']['tracks']['valid']
    noise = (raw_tracks(out)[..., 0] - raw_tracks(batch)[..., 0])[valid] / NORM[
        'tracks'
    ]['std'][0]
    assert noise.std().item() == pytest.approx(sigma, rel=0.03)
    assert noise.mean().item() == pytest.approx(0.0, abs=0.01)


@pytest.mark.parametrize('mode', ['relative', 'additive'])
def test_followers_keep_their_relation_to_the_smeared_feature(mode):
    """sig = d0 / unc must still hold, with unc unchanged, after smearing d0 with sig following."""
    batch = make_batch()
    smearing = Smearing('d0+sig', 'tracks', 0, mode, followers=(1,))
    out = smear_batch(batch, smearing, 0.3, NORM, 'jets', gen())
    valid = batch['constituents']['tracks']['valid']
    new = raw_tracks(out)[valid]
    torch.testing.assert_close(new[:, 2], raw_tracks(batch)[valid][:, 2])
    torch.testing.assert_close(new[:, 1], new[:, 0] / new[:, 2], rtol=1e-3, atol=1e-3)
    assert (new[:, 1] != raw_tracks(batch)[valid][:, 1]).float().mean() > 0.99


def test_additive_follower_of_a_zero_feature_is_left_unchanged():
    batch = make_batch()
    t = batch['constituents']['tracks']['continuous']
    t[0, 0, 0] = (0.0 - NORM['tracks']['mean'][0]) / NORM['tracks']['std'][
        0
    ]  # d0 = 0 exactly
    out = smear_batch(
        batch,
        Smearing('d0+sig', 'tracks', 0, 'additive', (1,)),
        0.3,
        NORM,
        'jets',
        gen(),
    )
    new = out['constituents']['tracks']['continuous']
    assert new[0, 0, 1] == t[0, 0, 1]
    assert new[0, 0, 0] != t[0, 0, 0]  # d0 itself is still smeared
    assert torch.isfinite(new[batch['constituents']['tracks']['valid']]).all()


def test_same_generator_state_gives_the_same_noise_on_different_batches():
    """Common random numbers: the noise depends on the generator only, not on the values (i.e. the model)."""
    a, b = make_batch(1), make_batch(2)
    out_a = smear_batch(a, D0_ADD, 0.2, NORM, 'jets', gen(7))
    out_b = smear_batch(b, D0_ADD, 0.2, NORM, 'jets', gen(7))
    noise_a = raw_tracks(out_a)[..., 0] - raw_tracks(a)[..., 0]
    noise_b = raw_tracks(out_b)[..., 0] - raw_tracks(b)[..., 0]
    valid = a['constituents']['tracks']['valid']
    torch.testing.assert_close(noise_a[valid], noise_b[valid], rtol=0, atol=1e-5)
    other = smear_batch(a, D0_ADD, 0.2, NORM, 'jets', gen(8))
    assert not torch.equal(
        other['constituents']['tracks']['continuous'],
        out_a['constituents']['tracks']['continuous'],
    )


def test_jet_feature_gets_one_noise_per_jet():
    batch = make_batch()
    out = smear_batch(
        batch, Smearing('pt', 'jets', 0, 'relative'), 0.1, NORM, 'jets', gen()
    )
    ratio = raw_jets(out)[:, 0] / raw_jets(batch)[:, 0]
    assert ratio.shape == (B,)
    assert ratio.log().std().item() == pytest.approx(0.1, rel=0.05)
    torch.testing.assert_close(
        out['constituents']['tracks']['continuous'],
        batch['constituents']['tracks']['continuous'],
        equal_nan=True,
    )


def test_object_without_normalisation_is_smeared_in_its_stored_units():
    batch = make_batch()
    out = smear_batch(batch, D0_ADD, 0.5, {}, 'jets', gen())
    valid = batch['constituents']['tracks']['valid']
    t_old = batch['constituents']['tracks']['continuous'][..., 0][valid]
    t_new = out['constituents']['tracks']['continuous'][..., 0][valid]
    assert (t_new - t_old).std().item() == pytest.approx(0.5, rel=0.03)


def test_resolve_smearings_maps_names_to_columns():
    entries = [
        {'object': 'jets', 'feature': 'pt', 'mode': 'relative'},
        {'object': 'tracks', 'feature': 'd0', 'mode': 'additive'},
        {
            'object': 'tracks',
            'feature': 'd0',
            'mode': 'additive',
            'followers': ['sig'],
            'name': 'd0+sig',
        },
    ]
    assert resolve_smearings(VARIABLES, 'jets', entries) == [
        Smearing('pt', 'jets', 0, 'relative'),
        Smearing('d0', 'tracks', 0, 'additive'),
        Smearing('d0+sig', 'tracks', 0, 'additive', (1,)),
    ]


@pytest.mark.parametrize(
    ('entry', 'error'),
    [
        ({'object': 'muons', 'feature': 'd0', 'mode': 'additive'}, KeyError),
        (
            {'object': 'tracks', 'feature': 'hits', 'mode': 'additive'},
            KeyError,
        ),  # categorical
        (
            {
                'object': 'tracks',
                'feature': 'd0',
                'mode': 'additive',
                'followers': ['pt'],
            },
            KeyError,
        ),
        ({'object': 'tracks', 'feature': 'd0', 'mode': 'scale'}, ValueError),
        (
            {
                'object': 'tracks',
                'feature': 'd0',
                'mode': 'additive',
                'followers': ['d0'],
            },
            ValueError,
        ),
    ],
)
def test_resolve_smearings_rejects_bad_entries(entry, error):
    with pytest.raises(error):
        resolve_smearings(VARIABLES, 'jets', [entry])


def test_resolve_smearings_rejects_duplicate_names():
    entry = {'object': 'tracks', 'feature': 'd0', 'mode': 'additive'}
    with pytest.raises(ValueError):
        resolve_smearings(VARIABLES, 'jets', [entry, entry])
