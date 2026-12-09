"""Paper figures: the downstream strategies of one model, epoch by epoch on validation jets (paper Secs. 5.2, 5.3).

``val_ce``  one panel per dropout setting: the validation cross-entropy of each strategy, mean over seeds with a
            band of ± its standard error (at the epochs every seed reached), a star at the lowest mean; the GN2
            reference as a level.
``latent``  one figure per dropout setting listed in ``latent.trainings``: a grid of latent metrics (rows and
            columns from ``latent.panels``), mean and standard-error band per strategy, a star at the epoch of the
            lowest mean validation cross-entropy of that strategy.

Colours follow the pretraining, line styles the strategy (as in ``paper_fig_downstream.py``, same config).  Every
word on the figures comes from the config's ``texts``; a missing or unknown key is an error.

Usage::

    python scripts/paper_fig_epochs.py --config paper/figure_configs/fig_downstream_small_RC.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import paper_figures_common as pfc  # noqa: E402

from matplotlib.lines import Line2D  # noqa: E402

plt = pfc.plt


def case_mean(
    runs: list[pfc.Run], case: str, setting: str, column: str
) -> pd.DataFrame | None:
    """Mean ± standard error of one column over the runs of a case and dropout setting (None: no run)."""
    curves = [r.table[column] for r in runs if r.case == case and r.dropout == setting]
    return pfc.mean_sem(curves) if curves else None


def draw_case(ax, m: pd.DataFrame, st: dict, star_epoch, cfg: dict) -> None:
    """One strategy's mean curve, its band, and a star at ``star_epoch``."""
    ax.fill_between(
        m.index,
        m['mean'] - m['sem'],
        m['mean'] + m['sem'],
        color=st['colour'],
        alpha=cfg['band_alpha'],
        lw=0,
    )
    ax.plot(m.index, m['mean'], color=st['colour'], ls=st['ls'])
    if star_epoch in m.index:
        ax.plot(
            star_epoch, m.loc[star_epoch, 'mean'], color=st['colour'], **cfg['star']
        )


def legend(fig, cfg: dict, extra: list[tuple]) -> None:
    """One entry per strategy (line breaks of the case labels become spaces), then ``extra`` (handle, label)."""
    handles, labels = [], []
    for case in cfg['cases']:
        st = pfc.style_of(cfg, case)
        handles.append(Line2D([], [], color=st['colour'], ls=st['ls']))
        labels.append(' '.join(cfg['texts']['case'][case].split('\n')))
    for handle, label in extra:
        handles.append(handle)
        labels.append(label)
    fig.legend(handles, labels, loc='outside lower center', ncol=cfg['legend_ncol'])


def plot_val_ce(runs: list[pfc.Run], ref: np.ndarray, cfg: dict) -> list[Path]:
    """Validation cross-entropy per epoch, one panel per dropout setting."""
    fc, texts = cfg['val_ce'], cfg['texts']
    tv = texts['val_ce']
    pfc.check_keys(tv, {'ylabel', 'xlabel', 'title', 'star'}, 'texts.val_ce')
    pfc.check_keys(tv['title'], cfg['dropout'], 'texts.val_ce.title')
    ce = cfg['columns']['ce']
    settings = list(cfg['dropout'])
    fig, axes = plt.subplots(
        1,
        len(settings),
        figsize=fc['figsize'],
        sharey=True,
        squeeze=False,
        layout='constrained',
    )
    for ax, setting in zip(axes[0], settings):
        pfc.draw_reference(ax, ref, cfg)
        for case in cfg['cases']:
            m = case_mean(runs, case, setting, ce)
            if m is not None:
                draw_case(ax, m, pfc.style_of(cfg, case), m['mean'].idxmin(), cfg)
        ax.set_title(tv['title'][setting])
        ax.set_xlabel(tv['xlabel'])
        ax.set_ylim(fc['ylim'])
    axes[0][0].set_ylabel(tv['ylabel'])
    star = Line2D([], [], ls='none', color='0.3', **cfg['star'])
    legend(
        fig, cfg, [(star, tv['star']), (pfc.reference_handle(cfg), texts['reference'])]
    )
    return pfc.save(fig, cfg['out_dir'], fc['filename'], cfg['formats'])


def plot_latent(runs: list[pfc.Run], cfg: dict, setting: str) -> list[Path]:
    """Latent metrics per epoch for one dropout setting, a grid of panels."""
    fc, texts = cfg['latent'], cfg['texts']
    tl = texts['latent']
    keys = [k for row in fc['panels'] for k in row]
    pfc.check_keys(tl, {'title', 'ylabel', 'xlabel', 'star'}, 'texts.latent')
    pfc.check_keys(tl['title'], keys, 'texts.latent.title')
    pfc.check_keys(tl['ylabel'], keys, 'texts.latent.ylabel')
    ce = cfg['columns']['ce']
    stars = {}
    for case in cfg['cases']:
        m = case_mean(runs, case, setting, ce)
        if m is not None:
            stars[case] = m['mean'].idxmin()
    n_rows, n_cols = len(fc['panels']), len(fc['panels'][0])
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=fc['figsize'],
        sharex=True,
        squeeze=False,
        layout='constrained',
    )
    for r, row in enumerate(fc['panels']):
        for c, key in enumerate(row):
            ax = axes[r][c]
            for case, epoch in stars.items():
                m = case_mean(runs, case, setting, cfg['columns'][key])
                draw_case(ax, m, pfc.style_of(cfg, case), epoch, cfg)
            ax.set_title(tl['title'][key])
            ax.set_ylabel(tl['ylabel'][key])
    for c in range(n_cols):
        axes[-1][c].set_xlabel(tl['xlabel'])
    star = Line2D([], [], ls='none', color='0.3', **cfg['star'])
    legend(fig, cfg, [(star, tl['star'])])
    name = pfc.fmt(fc['filename'], dropout=setting)
    return pfc.save(fig, cfg['out_dir'], name, cfg['formats'])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    cfg = pfc.load_config(args.config, 'downstream')
    pfc.apply_style(cfg['style'])
    pfc.check_downstream_texts(cfg)
    r = cfg['reference']
    ref = pfc.reference_best(r['metrics_glob'], r['column'], r['n_runs'])
    runs = pfc.load_runs(cfg)
    plot_val_ce(runs, ref, cfg)
    for setting in cfg['latent']['trainings']:
        plot_latent(runs, cfg, setting)


if __name__ == '__main__':
    main()
