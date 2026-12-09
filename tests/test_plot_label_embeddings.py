"""Summary, shared y range and figure of scripts/plot_label_embeddings.py on a tiny made-up metrics table."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import plot_label_embeddings as ple  # noqa: E402


def _tables():
    runs = pd.DataFrame(
        {
            'training': ['sc', 'sc', 'sc', 'sc', 'ft'],
            'case': ['ce', 'ce', 'ce', 'jc', 'jc'],
            'seed': [1, 2, 3, 1, 1],
            'pretraining': [None, None, None, None, 'p1'],
            'outlier': [False, False, True, False, False],
        },
        index=pd.Index(
            ['sc_ce_s1', 'sc_ce_s2', 'sc_ce_s3', 'sc_jc_s1', 'ft_jc_s1'], name='run'
        ),
    )
    rows = []
    for run, r in runs.iterrows():
        for group, value in (
            ('b', 1.0 + r.seed),
            ('all', 10.0 * r.seed + (100 if r.training == 'ft' else 0)),
        ):
            rows.append({'run': run, 'training': r.training, 'case': r.case, 'seed': r.seed, 'outlier': r.outlier,
                         'embedding': 'aggregator', 'group': group, 'n': 8, 'metric': 'effective_rank',
                         'value': value})  # fmt: skip
    return pd.DataFrame(rows), runs


def _plot_cfg():
    return {
        'panels': ['aggregator'], 'cases': ['ce', 'jc'], 'groups': {'b': {'colour': '#1f77b4', 'marker': 'o'},
        'all': {'colour': '#000000', 'marker': 'P'}}, 'group_offset': 0.2, 'jitter': 0.03, 'tick_rotation': 45,
        'border_tick_length': 10, 'legend_loc': 'outside lower center', 'run_marker': {'size': 4, 'alpha': 0.3}, 'mean_marker_size': 8, 'figsize': [4, 3],
        'ink': '#333333', 'fontsize': {'suptitle': 10, 'panel': 9},
        'texts': {'suptitle': {'effective_rank': '{training}, {n}'}, 'panel': {'aggregator': 'P'},
                  'ylabel': {'effective_rank': 'Y'}, 'group': {'b': 'b-jets', 'all': 'All'},
                  'case': {'ce': 'CE', 'jc': 'JC'}, 'case_tick': '{case} ({kept}/{total})',
                  'case_tick_pretrained': '{case}, from {pretraining} ({kept}/{total})', 'pretraining': {'p1': 'P1'},
                  'training': {'sc': 'Scratch', 'ft': 'Fine-tuned'}},
    }  # fmt: skip


def test_summary_leaves_the_outliers_out_per_training():
    metrics, _ = _tables()
    s = ple.summarise(metrics).set_index(['training', 'case', 'group'])
    assert s.loc[('sc', 'ce', 'b'), 'count'] == 2
    assert s.loc[('sc', 'ce', 'b'), 'mean'] == pytest.approx(
        2.5
    )  # seeds 1, 2; seed 3 is the outlier
    assert s.loc[('sc', 'ce', 'all'), 'std'] == pytest.approx(
        pd.Series([10.0, 20.0]).std()
    )
    assert s.loc[('ft', 'jc', 'all'), 'mean'] == pytest.approx(110.0)


def test_shared_y_range_holds_every_training():
    metrics, _ = _tables()
    low, high = ple.shared_ylims(metrics, ple.summarise(metrics), pad=0.0)[
        ('effective_rank', 'aggregator')
    ]
    assert (
        low <= 2.0 and high >= 110.0
    )  # sc's lowest b run and ft's 'all' run, outlier (30) not needed


def test_models_on_x_with_border_ticks_pretraining_and_flavours_in_the_legend(tmp_path):
    metrics, runs = _tables()
    summary = ple.summarise(metrics)
    fig = ple.plot_metric(
        'effective_rank', 'ft', metrics, summary, runs, _plot_cfg(), n=8
    )
    ax = fig.axes[0]
    assert list(ax.get_xticks()) == [-0.5, 0.5, 1.5]  # borders between the two models
    assert [t.get_text() for t in ax.get_xticklabels(minor=True)] == [
        'CE (0/0)',
        'JC, from P1 (1/1)',
    ]
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ['b-jets', 'All']
    assert fig.get_suptitle() == 'Fine-tuned, 8'
    fig.savefig(tmp_path / 'f.png')
    assert (tmp_path / 'f.png').stat().st_size > 0
    sc = ple.plot_metric(
        'effective_rank', 'sc', metrics, summary, runs, _plot_cfg(), n=8
    )
    assert [t.get_text() for t in sc.axes[0].get_xticklabels(minor=True)] == [
        'CE (2/3)',
        'JC (1/1)',
    ]


def test_stacked_panels_name_the_models_under_the_bottom_row_and_draw_separators():
    metrics, runs = _tables()
    metrics = pd.concat([metrics, metrics.assign(embedding='tracks_embedding')])
    cfg = _plot_cfg() | {
        'panels': ['tracks_embedding', 'aggregator'],
        'layout': [2, 1],
        'separate_before': ['jc'],
    }
    cfg['texts']['panel'] |= {'tracks_embedding': 'T'}
    fig = ple.plot_metric(
        'effective_rank', 'sc', metrics, ple.summarise(metrics), runs, cfg, n=8
    )
    top, bottom = fig.axes[:2]
    assert not any(
        t.get_text() for t in top.get_xticklabels(minor=True)
    )  # no model names above the bottom
    assert [t.get_text() for t in bottom.get_xticklabels(minor=True)] == [
        'CE (2/3)',
        'JC (1/1)',
    ]
    for ax in (top, bottom):  # the separator before 'jc' = the border at x 0.5
        assert any(list(line.get_xdata()) == [0.5, 0.5] for line in ax.get_lines())
