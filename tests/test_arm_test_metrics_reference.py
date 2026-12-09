"""scripts/arm_test_metrics.py: the reference tagger read from file columns or from salt test outputs of several
seeds, and the search floors as the mean over those models."""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import arm_test_metrics as atm  # noqa: E402

TRUTH = np.array([5, 4, 0, 15, 5, 0, 4, 5, 0, 0, 15, 5], dtype=np.int32)
PROBS = {'b': 'm_pb', 'c': 'm_pc', 'u': 'm_pu', 'tau': 'm_ptau'}
CUTS = [['pt', '>', 20000]]


def random_probs(rng: np.random.Generator, n: int) -> np.ndarray:
    p = rng.uniform(0.05, 1.0, size=(n, 4))
    return p / p.sum(axis=1, keepdims=True)


def write_jets(path: Path, columns: dict[str, np.ndarray], **compression) -> Path:
    dtype = np.dtype([(k, v.dtype) for k, v in columns.items()])
    jets = np.zeros(len(next(iter(columns.values()))), dtype=dtype)
    for k, v in columns.items():
        jets[k] = v
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, 'w') as f:
        f.create_dataset('jets', data=jets, **compression)
    return path


def write_prediction(path: Path, truth: np.ndarray, probs: np.ndarray) -> Path:
    cols = {'HadronConeExclTruthLabelID': truth}
    cols |= {
        col: probs[:, i].astype(np.float32) for i, col in enumerate(PROBS.values())
    }
    # LZ4 through hdf5plugin, as salt writes them
    return write_jets(path, cols, chunks=(4,), **hdf5plugin.LZ4())


@pytest.fixture
def split(tmp_path):
    """A 12-jet split file (the last two jets fail the pt cut) with one set of score columns of its own."""
    rng = np.random.default_rng(0)
    own = random_probs(rng, len(TRUTH))
    pt = np.full(len(TRUTH), 50_000.0)
    pt[-2:] = 10_000.0
    cols = {
        'pt': pt,
        'eta': np.zeros(len(TRUTH)),
        'HadronConeExclTruthLabelID': TRUTH,
    }
    cols |= {col: own[:, i].astype(np.float32) for i, col in enumerate(PROBS.values())}
    path = write_jets(tmp_path / 'val.h5', cols)
    return atm.Split(path, {'cuts': CUTS}), own


def test_file_columns_give_one_model_after_the_cuts(split):
    s, own = split
    scores = atm.reference_scores({'probs': PROBS}, 'val', s)
    assert list(scores) == [None]
    assert scores[None]['c'] == pytest.approx(own[:-2, 1])


def test_salt_outputs_give_one_model_per_seed_after_the_cuts(split, tmp_path):
    s, _ = split
    rng = np.random.default_rng(1)
    written = {}
    for seed in (424, 42):
        written[seed] = random_probs(rng, len(TRUTH))
        write_prediction(
            tmp_path / 'scores' / f'seed_{seed}' / 'best__test_val.h5',
            TRUTH,
            written[seed],
        )
    ref = {
        'probs': PROBS,
        'predictions': {'val': str(tmp_path / 'scores/seed_*/*__test_val.h5')},
    }
    scores = atm.reference_scores(ref, 'val', s)
    assert sorted(scores) == [42, 424]
    for seed, probs in written.items():
        assert scores[seed]['tau'] == pytest.approx(probs[:-2, 3])


def test_salt_outputs_must_match_the_split_row_by_row(split, tmp_path):
    s, _ = split
    rng = np.random.default_rng(2)
    shuffled = TRUTH[::-1].copy()
    write_prediction(
        tmp_path / 'seed_1' / 'p.h5', shuffled, random_probs(rng, len(TRUTH))
    )
    ref = {'probs': PROBS, 'predictions': {'val': str(tmp_path / 'seed_1' / 'p.h5')}}
    with pytest.raises(ValueError, match='rows are not those'):
        atm.reference_scores(ref, 'val', s)
    # one row short: salt stopped early, or num_test was set
    write_prediction(
        tmp_path / 'seed_2' / 'p.h5', TRUTH[:-1], random_probs(rng, len(TRUTH) - 1)
    )
    ref['predictions']['val'] = str(tmp_path / 'seed_2' / 'p.h5')
    with pytest.raises(ValueError, match='rows are not those'):
        atm.reference_scores(ref, 'val', s)


def test_salt_outputs_need_a_seed_directory_and_a_match(split, tmp_path):
    s, _ = split
    rng = np.random.default_rng(3)
    write_prediction(tmp_path / 'other' / 'p.h5', TRUTH, random_probs(rng, len(TRUTH)))
    ref = {'probs': PROBS, 'predictions': {'val': str(tmp_path / 'other' / 'p.h5')}}
    with pytest.raises(ValueError, match='seed_<n>'):
        atm.reference_scores(ref, 'val', s)
    ref['predictions']['val'] = str(tmp_path / 'nothing' / '*.h5')
    with pytest.raises(FileNotFoundError):
        atm.reference_scores(ref, 'val', s)


def test_floors_are_the_mean_over_reference_models(split):
    s, own = split
    rng = np.random.default_rng(4)
    models = {
        1: {f: own[s.mask, i] for i, f in enumerate(PROBS)},
        2: {f: p for f, p in zip(PROBS, random_probs(rng, int(s.mask.sum())).T)},
    }
    sc = {'working_point': 0.5, 'floor_frac': 0.9}
    fractions = {'c': 0.2, 'tau': 0.01}
    floor = atm.floors(s, models, fractions, sc)
    each = [s.rejections(p, fractions, [0.5]) for p in models.values()]
    for b in ('u', 'tau'):
        assert floor[b] == pytest.approx(
            0.9 * np.mean([e[f'{b}_rej@0.5'] for e in each])
        )
    # one model: its own rejection, as with the single production tagger before
    one = atm.floors(s, {None: models[1]}, fractions, sc)
    assert one['u'] == pytest.approx(0.9 * each[0]['u_rej@0.5'])
