"""Per-flavour bookkeeping, metrics and storage of scripts/embedding_groups.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import embedding_groups as eg  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from fm4tag.metrics import uniformity  # noqa: E402

GROUPS = {'b': 0, 'c': 1, 'light': 2, 'tau': 3, 'all': None}
NAMES = ['tracks_embedding', 'jets_embedding', 'aggregator']
CPU = torch.device('cpu')


class _Tagged(torch.nn.Module):
    """Stand-in for the clean forward: every row carries (label, file index) of its jet."""

    def forward(self, batch: dict) -> dict:
        tracks = batch['constituents']['tracks']
        z_jet = batch['global']
        return {
            'jets_embedding': z_jet,
            'aggregator': 2 * z_jet,
            'tracks_embedding': tracks['continuous'][
                tracks['valid']
            ],  # jet-major, as encode_clean packs it
        }


def _batches(n_batches: int = 12, B: int = 32, C: int = 5) -> list[dict]:
    g = torch.Generator().manual_seed(0)
    batches = []
    for i in range(n_batches):
        label = torch.randint(0, 4, (B,), generator=g)
        tag = torch.stack(
            [label.float(), torch.arange(i * B, (i + 1) * B, dtype=torch.float32)], 1
        )
        valid = torch.rand(B, C, generator=g) < 0.6  # some jets without tracks
        cont = tag[:, None, :].expand(B, C, 2).clone()
        cont[~valid] = float('nan')  # padded slots hold NaN in the real data
        batches.append(
            {
                'label': label,
                'global': tag,
                'constituents': {'tracks': {'continuous': cont, 'valid': valid}},
            }
        )
    return batches


def _collect(batches, n, names=NAMES):
    return eg.collect(_Tagged(), batches, names, ['tracks'], GROUPS, n, CPU, 'bf16')


def test_tracks_take_the_label_of_their_jet():
    batch = {
        'label': torch.tensor([0, 3, 1]),
        'constituents': {
            'tracks': {
                'valid': torch.tensor(
                    [[1, 1, 0], [0, 0, 0], [1, 0, 1]], dtype=torch.bool
                )
            }
        },
    }
    labels = eg.row_labels(batch, NAMES, ['tracks'])
    assert labels['tracks_embedding'].tolist() == [0, 0, 1, 1]
    assert labels['aggregator'].tolist() == [0, 3, 1]


def test_every_group_holds_n_rows_of_its_flavour():
    emb = _collect(_batches(), n=20)
    for name in NAMES:
        for group, code in GROUPS.items():
            z = emb[name][group]
            assert z.shape == (20, 2) and z.dtype == torch.float32
            if code is not None:  # the stand-in aggregator doubles the tag
                assert (z[:, 0] == code * (2 if name == 'aggregator' else 1)).all(), (
                    name,
                    group,
                )
    torch.testing.assert_close(
        emb['aggregator']['tau'], 2 * emb['jets_embedding']['tau']
    )


def test_all_is_the_first_rows_in_file_order():
    batches = _batches()
    emb = _collect(batches, n=40)
    assert emb['jets_embedding']['all'][:, 1].tolist() == list(range(40))
    tracks = torch.cat(
        [
            b['constituents']['tracks']['continuous'][
                b['constituents']['tracks']['valid']
            ]
            for b in batches
        ]
    )
    torch.testing.assert_close(emb['tracks_embedding']['all'], tracks[:40])


def test_reading_stops_once_every_group_is_full():
    seen = []

    def batches():
        for b in _batches(n_batches=50):
            seen.append(b)
            yield b

    _collect(batches(), n=10)
    assert 0 < len(seen) < 50


def test_too_few_rows_or_a_missing_embedding_raise():
    with pytest.raises(ValueError, match='only'):
        _collect(_batches(n_batches=1), n=1000)
    with pytest.raises(ValueError, match='not returned'):
        _collect(_batches(), n=5, names=['nope_embedding'])


def test_all_pairs_uniformity_equals_the_pdist_definition_in_blocks():
    z = torch.randn(700, 16, generator=torch.Generator().manual_seed(1))
    reference = float(
        uniformity(z, max_samples=10_000)
    )  # 700 rows: no subsample, every pair
    assert eg.uniformity_all_pairs(z, block=128) == pytest.approx(reference, abs=1e-5)
    assert eg.uniformity_all_pairs(z, block=10_000) == pytest.approx(
        reference, abs=1e-5
    )


def test_group_metrics_are_deterministic_and_restore_the_matmul_precision():
    z = torch.randn(5000, 16, generator=torch.Generator().manual_seed(2))
    torch.set_float32_matmul_precision('high')
    try:
        a, b = (
            eg.group_metrics(z, torch.device('cpu')),
            eg.group_metrics(z, torch.device('cpu')),
        )
        assert (
            a == b
            and set(a) == set(eg.METRICS)
            and all(np.isfinite(v) for v in a.values())
        )
        assert torch.get_float32_matmul_precision() == 'high'
    finally:
        torch.set_float32_matmul_precision('highest')


def test_callback_metrics_are_reproducible_under_the_seed():
    z = torch.randn(
        5000, 16, generator=torch.Generator().manual_seed(1)
    )  # > 4096: uniformity subsamples
    a, b = eg.callback_metrics(z, seed=0), eg.callback_metrics(z, seed=0)
    assert a == b and set(a) == set(eg.METRICS)
    assert eg.callback_metrics(z, seed=1)['uniformity'] != a['uniformity']


def test_save_load_round_trip(tmp_path):
    emb = {'aggregator': {'b': torch.randn(8, 4), 'all': torch.randn(8, 4)}}
    eg.save_run(tmp_path / 'ce_s1.npz', emb, {'run': 'ce_s1'})
    back = eg.load_run(tmp_path / 'ce_s1.npz')
    for group, z in emb['aggregator'].items():
        assert back['aggregator'][group].dtype == np.float16
        np.testing.assert_array_equal(
            back['aggregator'][group], z.numpy().astype(np.float16)
        )
    assert yaml.safe_load((tmp_path / 'ce_s1.yaml').read_text()) == {'run': 'ce_s1'}
    with pytest.raises(ValueError, match='non-finite'):
        eg.save_run(
            tmp_path / 'big.npz', {'aggregator': {'b': torch.full((2, 2), 1e6)}}, {}
        )
