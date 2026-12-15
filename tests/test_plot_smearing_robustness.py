"""scripts/plot_smearing_robustness.py: relative values per run, inf handling, summary over runs, one figure."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import plot_smearing_robustness as psr  # noqa: E402


def rows(run_dir: str, arm: str, u_nominal: float, u_smeared: float) -> list[dict]:
    base = {
        'arm': arm,
        'run_dir': run_dir,
        'smearing': 'd0',
        'wp': 0.77,
        'cut': 1.2,
        'c_rej': 10.0,
        'tau_rej': 80.0,
    }
    return [
        base | {'sigma': 0.0, 'b_eff': 0.77, 'u_rej': u_nominal},
        base | {'sigma': 0.1, 'b_eff': 0.75, 'u_rej': u_smeared},
    ]


@pytest.fixture
def per_run(tmp_path: Path) -> Path:
    d = tmp_path / 'per_run'
    d.mkdir()
    pd.DataFrame(rows('/r/a', 'sc', 100.0, 50.0)).to_csv(d / 'a.csv', index=False)
    pd.DataFrame(rows('/r/b', 'sc', 200.0, 150.0)).to_csv(d / 'b.csv', index=False)
    pd.DataFrame(rows('/r/c', 'ft_p0', 100.0, np.inf)).to_csv(d / 'c.csv', index=False)
    return d


def test_read_per_run_turns_inf_into_nan(per_run):
    df = psr.read_per_run(per_run)
    assert len(df) == 6
    assert df.u_rej.isna().sum() == 1
    assert np.isfinite(df[list(psr.METRICS)].dropna()).all().all()


def test_read_per_run_keeps_sigmas_up_to_sigma_max(per_run):
    df = psr.read_per_run(per_run, sigma_max=0.05)
    assert sorted(df.sigma.unique()) == [0.0]
    assert len(psr.read_per_run(per_run, sigma_max=0.1)) == 6


def test_read_per_run_without_csv_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        psr.read_per_run(tmp_path)


def test_relative_is_each_runs_own_ratio_and_the_mean_is_over_runs(per_run):
    df = psr.add_relative(psr.read_per_run(per_run))
    assert (df[df.sigma == 0].u_rej_relative == 1.0).all()
    s = psr.summarise(df).set_index(['arm', 'sigma'])
    sc = s.loc[('sc', 0.1)]
    # mean of the ratios 0.5 and 0.75, not the ratio of the means (100 / 150)
    assert sc.u_rej_relative_mean == pytest.approx(0.625)
    assert sc.u_rej_relative_std == pytest.approx(np.std([0.5, 0.75], ddof=1))
    assert sc.u_rej_absolute_mean == pytest.approx(100.0)
    assert sc.u_rej_absolute_count == 2
    assert s.loc[('ft_p0', 0.1)].u_rej_relative_count == 0  # the inf is not averaged in


def test_duplicate_nominal_rows_raise(per_run):
    df = psr.read_per_run(per_run)
    with pytest.raises(ValueError):
        psr.add_relative(pd.concat([df, df[df.sigma == 0]]))


def plot_config() -> dict:
    return {
        'cases': {
            'sc': {'colour': 'black'},
            'ft_p0': {'colour': 'blue'},
            'fr_p2': {'colour': 'green'},
        },
        'blocks': {'nodrop': {'sc': 'sc', 'ft_p0': 'ft_p0', 'fr_p2': 'fr_p2'}},
        'working_points': [0.77],
        'groups': {
            'light': [
                ['b_eff', 'absolute'],
                ['u_rej', 'absolute'],
                ['u_rej', 'relative'],
            ]
        },
        'xscale': {'name': 'symlog', 'kwargs': {'linthresh': 0.01}},
        'show_n': True,
        'figsize': [9, 3],
        'dpi': 50,
        'line': {'linewidth': 1.0},
        'band_alpha': 0.2,
        'reference_line': {'color': 'grey'},
        'texts': {
            'case': {'sc': 'A', 'ft_p0': 'B', 'fr_p2': 'C'},
            'n_runs': ' ({n})',
            'block': {'nodrop': 'block'},
            'title': '{smearing} {wp:.0f}',
            'column': {
                'b_eff_absolute': 'x',
                'u_rej_absolute': 'y',
                'u_rej_relative': 'z',
            },
            'xlabel': {'default': 'sigma'},
            'smearing': {'d0': 'D0'},
        },
    }


def test_figure_is_written_and_a_case_without_runs_is_skipped(
    per_run, tmp_path, capsys
):
    summary = psr.summarise(psr.add_relative(psr.read_per_run(per_run)))
    out = tmp_path / 'fig' / 'd0.png'
    pc = plot_config()
    psr.plot_smearing(summary, 'd0', 'nodrop', 0.77, pc['groups']['light'], pc, out)
    assert out.stat().st_size > 0
    assert 'no runs of fr_p2' in capsys.readouterr().out


def test_a_missing_text_raises(per_run, tmp_path):
    summary = psr.summarise(psr.add_relative(psr.read_per_run(per_run)))
    pc = plot_config()
    del pc['texts']['column']['u_rej_relative']
    with pytest.raises(KeyError):
        psr.plot_smearing(
            summary, 'd0', 'nodrop', 0.77, pc['groups']['light'], pc, tmp_path / 'x.png'
        )
