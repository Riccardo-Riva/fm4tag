"""The epoch figures of ``plot_case_grid.py``: one panel per metric, epoch by epoch, in two versions.

plot_epochs        every run one line in its case's colour, a star at the epoch of the run's lowest validation CE
plot_epochs_mean   per case, the mean over its runs as a line and ± the standard error of that mean (sample std /
                   sqrt(n)) as a band, at the epochs every run of the case has reached (a run still going or stopped
                   early ends the case's curve); a star at the epoch of the lowest mean validation CE
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

# PNG only, never a GUI window (a dead X11 forward would hang plt.subplots()).
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402 -- after use()
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import plot_arm_epochs as pae  # noqa: E402 -- star style
import plot_val_curves as pvc  # noqa: E402 -- metric readers
from case_grid_common import (  # noqa: E402
    case_label,
    draw_reference,
    finish,
    reference_handle,
)


def mean_over_runs(series: list[pd.DataFrame]) -> pd.DataFrame:
    """Mean over runs and its standard error, per epoch, at the epochs every run has reached.

    Args:
        series: One ``epoch`` / ``value`` frame per run (``plot_val_curves.read_metric``).

    Returns:
        Columns ``epoch``, ``mean``, ``sem`` (sample std / sqrt(n); NaN for a single run) and ``n``.
    """
    wide = pd.concat(
        [s.set_index('epoch')['value'] for s in series], axis=1, keys=range(len(series))
    ).dropna()
    n = wide.shape[1]
    return pd.DataFrame(
        {
            'epoch': wide.index.to_numpy(),
            'mean': wide.mean(axis=1).to_numpy(),
            'sem': (wide.std(axis=1, ddof=1) / np.sqrt(n)).to_numpy(),
            'n': n,
        }
    )


def new_figure(ec: dict):
    nrows, ncols = ec['layout']
    fig, axes = plt.subplots(
        nrows, ncols, figsize=tuple(ec['figsize']), sharex=True, squeeze=False
    )
    return fig, axes, axes.flatten()


def decorate(axes, gc: dict, ec: dict, training: str, ref) -> bool:
    """Reference level, titles, labels and y ranges; returns whether the reference is drawn."""
    texts, flat = gc['texts'], axes.flatten()
    ylims = {**gc.get('panel_ylim', {}), **gc['trainings'][training].get('ylim', {})}
    rc = gc.get('reference') or {}
    ref_panels = set(
        rc['panel'] if isinstance(rc.get('panel'), list) else [rc.get('panel')]
    )
    with_ref = (
        bool(ref)
        and training in rc['trainings']
        and bool(ref_panels & set(ec['panels']))
    )
    for ax, key in zip(flat, ec['panels']):
        if with_ref and key in ref_panels:
            draw_reference(ax, ref, gc['reference'])
        ax.set_title(texts['panel'][key], fontsize=10)
        ax.set_ylabel(texts['ylabel'][key])
        ax.grid(True, alpha=0.3)
        if key in ylims:
            ax.set_ylim(*ylims[key])
    for ax in axes[-1]:
        ax.set_xlabel(texts['xlabel'])
    for ax in flat[len(ec['panels']) :]:
        ax.set_visible(False)
    return with_ref


def case_handles(runs: pd.DataFrame, gc: dict, training: str) -> list[Line2D]:
    return [
        Line2D(
            [],
            [],
            color=c['colour'],
            linewidth=2.0,
            label=case_label(runs, gc['texts'], training, k).replace('\n', ' '),
        )
        for k, c in gc['cases'].items()
    ]


def star_handle(gc: dict, label: str) -> Line2D:
    return Line2D([], [], label=label, **pae.star_style(gc['ink'], gc['best_marker']))


def plot_epochs(
    runs: pd.DataFrame, gc: dict, training: str, name: str, ref, out_path: Path
) -> None:
    """One panel per metric of ``epoch_figures.<name>``, every run of ``training`` one line."""
    ec, texts = gc['epoch_figures'][name], gc['texts']
    offset = int(gc['epoch_offset'])
    fig, axes, flat = new_figure(ec)
    for run in runs[runs['training'] == training].itertuples():
        csv_path = pvc.find_metrics(Path(run.run_dir))
        colour = gc['cases'][run.case]['colour']
        for ax, key in zip(flat, ec['panels']):
            s = pvc.read_metric(csv_path, gc['columns'][key])
            epochs = s['epoch'] + offset
            ax.plot(
                epochs,
                s['value'],
                color=colour,
                linewidth=float(gc['linewidth']),
                alpha=float(gc['alpha']),
            )
            at_best = s.loc[epochs == run.best_epoch, 'value']
            if len(at_best):
                ax.plot(
                    [run.best_epoch],
                    [float(at_best.iloc[0])],
                    zorder=6,
                    **pae.star_style(colour, gc['best_marker']),
                )
    with_ref = decorate(axes, gc, ec, training, ref)
    handles = case_handles(runs, gc, training) + [star_handle(gc, texts['best_epoch'])]
    if with_ref:
        handles.append(reference_handle(gc))
    finish(fig, handles, out_path, gc.get('legend_ncol'))


def plot_epochs_mean(
    runs: pd.DataFrame, gc: dict, training: str, name: str, ref, out_path: Path
) -> None:
    """One panel per metric of ``epoch_figures.<name>``, each case of ``training`` its mean ± standard error."""
    ec, texts, mc = gc['epoch_figures'][name], gc['texts'], gc['epoch_mean']
    offset = int(gc['epoch_offset'])
    fig, axes, flat = new_figure(ec)
    keys = list(dict.fromkeys([*ec['panels'], 'val_ce']))  # val_ce places the star
    for case, cc in gc['cases'].items():
        sel = runs[(runs['training'] == training) & (runs['case'] == case)]
        if sel.empty:
            continue
        csvs = [pvc.find_metrics(Path(d)) for d in sel['run_dir']]
        curves = {
            k: mean_over_runs([pvc.read_metric(c, gc['columns'][k]) for c in csvs])
            for k in keys
        }
        val = curves['val_ce']
        best = int(val.loc[val['mean'].idxmin(), 'epoch']) if len(val) else None
        for ax, key in zip(flat, ec['panels']):
            m = curves[key]
            x = m['epoch'] + offset
            ax.fill_between(
                x,
                m['mean'] - m['sem'],
                m['mean'] + m['sem'],
                color=cc['colour'],
                alpha=float(mc['band_alpha']),
                linewidth=0,
            )
            ax.plot(x, m['mean'], color=cc['colour'], linewidth=float(mc['linewidth']))
            at_best = m.loc[m['epoch'] == best, 'mean']
            if len(at_best):
                ax.plot(
                    [best + offset],
                    [float(at_best.iloc[0])],
                    zorder=6,
                    **pae.star_style(cc['colour'], gc['best_marker']),
                )
    with_ref = decorate(axes, gc, ec, training, ref)
    handles = case_handles(runs, gc, training) + [
        Patch(
            facecolor=gc['ink'], alpha=float(mc['band_alpha']), label=texts['mean_band']
        ),
        star_handle(gc, texts['best_epoch_mean']),
    ]
    if with_ref:
        handles.append(reference_handle(gc))
    finish(fig, handles, out_path, gc.get('legend_ncol'))
