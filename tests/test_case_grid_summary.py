"""scripts/case_grid_summary.py and plot_case_grid's test-metric join: a summary figure of a per-run column of
arm_test_metrics' per_run.csv, with the reference's level over its models and the infeasible runs marked."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import case_grid_summary as cgs  # noqa: E402
import plot_case_grid as pcg  # noqa: E402

COL = 'optimal_c_rej@0.77'


@pytest.fixture
def runs():
    return pd.DataFrame(
        {
            'training': 't',
            'case': ['a', 'a', 'b'],
            'pretraining': '',
            'completed': True,
            'best_val_ce': [0.62, 0.63, 0.64],
            'run_dir': ['/s/a/seed_1', '/s/a/seed_2', '/s/b/seed_1'],
        }
    )


@pytest.fixture
def per_run():
    """Two reference rows (no run directory), three runs, one extra run nobody plots."""
    return pd.DataFrame(
        {
            'arm': ['GN2', 'GN2', 'x', 'x', 'y', 'y'],
            'seed': [42, 424, 1, 2, 1, 9],
            'run_dir': [np.nan, np.nan, '/s/a/seed_1', '/s/a/seed_2', '/s/b/seed_1', '/s/z/seed_9'],
            'feasible': [np.nan, np.nan, True, False, True, True],
            COL: [10.0, 12.0, 11.0, 13.0, 9.0, 1.0],
        }
    )  # fmt: skip


def test_runs_get_their_own_row_of_the_test_metrics(runs, per_run):
    joined = pcg.add_test_metrics(runs, per_run, [COL])
    assert joined[COL].tolist() == [11.0, 13.0, 9.0]
    assert joined['feasible'].tolist() == [True, False, True]
    with pytest.raises(ValueError, match='no row in the test metrics'):
        pcg.add_test_metrics(runs, per_run.iloc[:4], [COL])


def test_reference_level_is_over_its_models(per_run):
    mean, std, n = pcg.column_level(per_run, 'GN2', COL)
    assert (mean, n) == (11.0, 2)
    assert std == pytest.approx(np.sqrt(2.0))
    with pytest.raises(ValueError, match='no GN3 row'):
        pcg.column_level(per_run, 'GN3', COL)


def config(**figure) -> dict:
    return {
        'cases': {'a': {'colour': '#2a78d6'}, 'b': {'colour': '#eb6834'}},
        'summary_figures': {
            'f': {'filename': 'f.png', 'trainings': ['t'], 'figsize': [4, 3]} | figure
        },
        'reference': {
            'trainings': ['t'],
            'colour': '#555555',
            'linestyle': '--',
            'band_alpha': 0.15,
        },
        'runs_offset': 0.0,
        'jitter': 0.04,
        'mean_offset': 0.0,
        'run_marker': {'size': 3.5, 'alpha': 0.35},
        'ink': '#333333',
        'texts': {
            'case': {'a': 'A', 'b': 'B'},
            'case_pretrained': '{case} {pretraining}',
            'pretraining': {},
            'training': {'t': 'T'},
            'summary': {
                'ylabel': 'CE',
                'mean': '{mean:.4f}',
                'run': 'run',
                'run_stopped': 'stopped',
                'mean_std': 'mean',
                'off_scale': 'off',
                'infeasible': 'infeasible',
            },
            'summary_figures': {'f': {'ylabel': 'c-rej', 'mean': '{mean:.1f}'}},
            'reference': 'ref',
        },
    }


def drawn(monkeypatch):
    """Replace the save step: keep the figure and its legend labels."""
    out = {}

    def keep(fig, handles, out_path, ncol=None):
        out['fig'], out['labels'] = fig, [h.get_label() for h in handles]

    monkeypatch.setattr(cgs, 'finish', keep)
    return out


def test_column_figure_plots_the_column_and_marks_infeasible_runs(
    runs, per_run, monkeypatch, tmp_path
):
    joined = pcg.add_test_metrics(runs, per_run, [COL])
    out = drawn(monkeypatch)
    gc = config(column=COL, mark_infeasible=True)
    cgs.plot_summary(joined, gc, 'f', (11.0, 1.0, 2), tmp_path / 'f.png')
    (ax,) = out['fig'].axes
    points = {
        ln.get_marker(): float(ln.get_ydata()[0])
        for ln in ax.get_lines()
        if ln.get_linestyle() == 'None'
    }
    assert points['x'] == 13.0  # the one infeasible run, as a cross
    assert ax.get_ylabel() == 'c-rej'  # the figure's own wording
    assert [t.get_text() for t in ax.texts] == ['12.0', '9.0']  # case means
    assert out['labels'] == ['run', 'infeasible', 'mean', 'ref']
    # no ylim given: room below the lowest point for the printed means
    low, high = ax.get_ylim()
    assert low < 9.0 - 0.15 * (high - low)


def test_default_figure_is_the_lowest_validation_ce_without_crosses(
    runs, monkeypatch, tmp_path
):
    out = drawn(monkeypatch)
    gc = config(ylim=[0.6, 0.7])
    del gc['texts']['summary_figures']  # the shared wording only
    cgs.plot_summary(runs, gc, 'f', None, tmp_path / 'f.png')
    (ax,) = out['fig'].axes
    assert not [ln for ln in ax.get_lines() if ln.get_marker() == 'x']
    assert [t.get_text() for t in ax.texts] == ['0.6250', '0.6400']
    assert ax.get_ylabel() == 'CE'
    assert out['labels'] == ['run', 'mean']
    assert ax.get_ylim() == (0.6, 0.7)
