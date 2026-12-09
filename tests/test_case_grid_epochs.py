"""scripts/case_grid_epochs.py: the per-run and the mean ± standard-error epoch figures of plot_case_grid."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import case_grid_epochs as cge  # noqa: E402
import plot_case_grid as pcg  # noqa: E402


def series(values: list[float]) -> pd.DataFrame:
    return pd.DataFrame({'epoch': range(len(values)), 'value': values})


def test_mean_over_runs_keeps_the_epochs_every_run_reached():
    m = cge.mean_over_runs([series([1.0, 2.0, 3.0]), series([3.0, 4.0])])
    assert m['epoch'].tolist() == [0, 1]
    assert m['mean'].tolist() == [2.0, 3.0]
    # sample std of (1, 3) is sqrt(2); / sqrt(2 runs) = 1
    assert m['sem'].tolist() == pytest.approx([1.0, 1.0])
    assert m['n'].tolist() == [2, 2]


def test_mean_over_runs_of_one_run_has_no_error():
    m = cge.mean_over_runs([series([0.5, 0.4])])
    assert m['mean'].tolist() == [0.5, 0.4]
    assert m['sem'].isna().all()


def write_run(root: Path, name: str, val: list[float], erank: list[float]) -> Path:
    run_dir = root / name / 'seed_1'
    csv = run_dir / 'cell' / 'version_0' / 'metrics.csv'
    csv.parent.mkdir(parents=True)
    pd.DataFrame({'epoch': range(len(val)), 'val/ce': val, 'val/erank': erank}).to_csv(
        csv, index=False
    )
    return run_dir


@pytest.fixture
def grid(tmp_path):
    """Two cases of one training: case a with two runs (one stops an epoch early), case b with one."""
    runs = pd.DataFrame(
        [
            {
                'training': 't',
                'case': 'a',
                'pretraining': '',
                'best_epoch': 2,
                'run_dir': str(
                    write_run(tmp_path, 'a1', [0.9, 0.7, 0.8], [10, 20, 30])
                ),
            },
            {
                'training': 't',
                'case': 'a',
                'pretraining': '',
                'best_epoch': 2,
                'run_dir': str(write_run(tmp_path, 'a2', [0.7, 0.5], [30, 40])),
            },
            {
                'training': 't',
                'case': 'b',
                'pretraining': '',
                'best_epoch': 1,
                'run_dir': str(write_run(tmp_path, 'b1', [0.6, 0.65, 0.7], [5, 6, 7])),
            },
        ]
    )
    texts = {
        'case': {'a': 'A', 'b': 'B'},
        'case_pretrained': '{case} {pretraining}',
        'pretraining': {},
        'panel': {'val_ce': 'Val', 'agg_erank': 'Rank'},
        'ylabel': {'val_ce': 'CE', 'agg_erank': 'Rank'},
        'xlabel': 'Epoch',
        'best_epoch': 'best',
        'best_epoch_mean': 'best mean',
        'mean_band': 'band',
        'reference': 'ref',
    }
    gc = {
        'epoch_offset': 1,
        'columns': {'val_ce': 'val/ce', 'agg_erank': 'val/erank'},
        'cases': {'a': {'colour': '#2a78d6'}, 'b': {'colour': '#eb6834'}},
        'trainings': {'t': {}},
        'epoch_figures': {
            'f': {
                'layout': [1, 2],
                'figsize': [6, 3],
                'panels': ['val_ce', 'agg_erank'],
            }
        },
        'epoch_mean': {'linewidth': 1.5, 'band_alpha': 0.25},
        'linewidth': 1.0,
        'alpha': 0.75,
        'ink': '#333333',
        'best_marker': {'marker': '*', 'size': 9, 'edge': 'white', 'edge_width': 0.5},
        'texts': texts,
    }
    return runs, gc


def drawn(monkeypatch):
    """Replace the save step: keep the figure and its legend labels."""
    out = {}

    def keep(fig, handles, out_path, ncol=None):
        out['fig'], out['labels'] = fig, [h.get_label() for h in handles]

    monkeypatch.setattr(cge, 'finish', keep)
    return out


def test_mean_figure_draws_each_case_mean_and_star(grid, monkeypatch, tmp_path):
    runs, gc = grid
    out = drawn(monkeypatch)
    cge.plot_epochs_mean(runs, gc, 't', 'f', None, tmp_path / 'x.png')
    val_ax, rank_ax = out['fig'].axes
    lines = [ln for ln in val_ax.get_lines() if ln.get_linestyle() != 'None']
    # case a: the two runs share epochs 0-1 only (shown as 1-2), mean (0.8, 0.6); case b: its one run
    assert np.asarray(lines[0].get_xdata()).tolist() == [1, 2]
    assert np.asarray(lines[0].get_ydata()) == pytest.approx([0.8, 0.6])
    assert np.asarray(lines[1].get_ydata()) == pytest.approx([0.6, 0.65, 0.7])
    # the star sits at the lowest MEAN val CE (case a: epoch 2), on every panel
    stars = [ln for ln in rank_ax.get_lines() if ln.get_marker() == '*']
    assert [(float(s.get_xdata()[0]), float(s.get_ydata()[0])) for s in stars] == [
        (2.0, 30.0),
        (1.0, 5.0),
    ]
    assert out['labels'] == ['A', 'B', 'band', 'best mean']


def test_both_figures_are_written(grid, tmp_path):
    runs, gc = grid
    cge.plot_epochs(runs, gc, 't', 'f', None, tmp_path / 'runs.png')
    cge.plot_epochs_mean(runs, gc, 't', 'f', None, tmp_path / 'mean.png')
    assert (tmp_path / 'runs.png').stat().st_size > 0
    assert (tmp_path / 'mean.png').stat().st_size > 0


def test_plot_case_grid_keeps_the_run_checks_label_embeddings_uses():
    assert callable(pcg.expected) and callable(pcg.check_run)
