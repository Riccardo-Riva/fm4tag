"""The summary figures of ``plot_case_grid.py``: per kind of training, one value of every run (by default its lowest
validation CE) and the mean ± std of each case."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

# PNG only, never a GUI window (a dead X11 forward would hang plt.subplots()).
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402 -- after use()
from matplotlib.lines import Line2D  # noqa: E402

from case_grid_common import (  # noqa: E402
    case_label,
    draw_reference,
    finish,
    reference_handle,
)

# Share of the automatic y range added below the data, for the means printed at the bottom of each panel.
TEXT_ROOM = 0.2


def plot_summary(runs: pd.DataFrame, gc: dict, name: str, ref, out_path: Path) -> None:
    """One panel per kind of training: one value of every run and the mean ± std of each case.

    Args:
        runs: one row per run (``plot_case_grid.load_runs``), plus the figure's ``column`` when it has one.
        gc: the ``case_grid`` config; the figure is ``gc['summary_figures'][name]``.
        name: the figure's key.  Its ``column`` (default ``best_val_ce``) is the value plotted; with
            ``mark_infeasible`` the runs whose ``feasible`` is False get their own marker.  ``texts.summary`` holds
            the wording, overridden key by key by ``texts.summary_figures.<name>`` when given.
        ref: (mean, std, n) of the reference model, or None.
        out_path: the PNG written.
    """
    fc, texts = gc['summary_figures'][name], gc['texts']
    st = texts['summary'] | texts.get('summary_figures', {}).get(name, {})
    column = fc.get('column', 'best_val_ce')
    mark_infeasible = bool(fc.get('mark_infeasible', False))
    ylim = fc.get('ylim')
    trainings = fc['trainings']
    fig, axes = plt.subplots(
        1, len(trainings), figsize=tuple(fc['figsize']), sharey=True, squeeze=False
    )
    any_stopped = any_off_scale = any_ref = any_infeasible = False
    for ax, training in zip(axes[0], trainings):
        if ref and training in gc['reference']['trainings']:
            draw_reference(ax, ref, gc['reference'])
            any_ref = True
        for i, (case, cc) in enumerate(gc['cases'].items()):
            sel = runs[(runs['training'] == training) & (runs['case'] == case)]
            n = len(sel)
            xs = (
                i
                + float(gc['runs_offset'])
                + (np.arange(n) - (n - 1) / 2) * float(gc['jitter'])
            )
            infeasible = (
                ~sel['feasible'].astype(bool)
                if mark_infeasible
                else pd.Series(False, index=sel.index)
            )
            for x, value, completed, bad in zip(
                xs, sel[column], sel['completed'], infeasible
            ):
                ax.plot(
                    x,
                    value,
                    linestyle='none',
                    marker='x' if bad else 'o',
                    markersize=float(gc['run_marker']['size']) * (1.6 if bad else 1.0),
                    color=cc['colour'],
                    mfc=cc['colour'] if completed else 'white',
                    alpha=1.0 if bad else float(gc['run_marker']['alpha']),
                    zorder=3 if bad else 2,
                )
                any_stopped |= not completed
                any_infeasible |= bool(bad)
            mean, std = sel[column].mean(), sel[column].std(ddof=1)
            ax.errorbar(
                i + float(gc['mean_offset']),
                mean,
                yerr=std,
                marker='D',
                markersize=7,
                color=cc['colour'],
                capsize=4,
                elinewidth=1.4,
                mew=1.4,
                zorder=4,  # on top of the single runs it overlaps
            )
            ax.text(
                i,
                0.015,
                st['mean'].format(mean=mean, std=std),
                transform=ax.get_xaxis_transform(),
                ha='center',
                va='bottom',
                fontsize=7.5,
                color=cc['colour'],
            )
            if ylim and mean > ylim[1]:
                any_off_scale = True
                ax.plot(
                    i,
                    0.97,
                    transform=ax.get_xaxis_transform(),
                    linestyle='none',
                    marker='^',
                    markersize=9,
                    color=cc['colour'],
                    clip_on=False,
                )
        ax.set_xticks(range(len(gc['cases'])))
        ax.set_xticklabels(
            [case_label(runs, texts, training, c) for c in gc['cases']], fontsize=9
        )
        ax.set_xlim(-0.6, len(gc['cases']) - 0.4)
        ax.set_title(texts['training'][training], fontsize=10)
        ax.grid(True, axis='y', alpha=0.3)
    axes[0][0].set_ylabel(st['ylabel'])
    if ylim:
        axes[0][0].set_ylim(*ylim)
    else:
        low, high = axes[0][0].get_ylim()
        axes[0][0].set_ylim(low - TEXT_ROOM * (high - low), high)
    ink = gc['ink']
    handles = [
        Line2D(
            [],
            [],
            linestyle='none',
            marker='o',
            markersize=5,
            color=ink,
            label=st['run'],
        )
    ]
    if any_stopped:
        handles.append(
            Line2D(
                [],
                [],
                linestyle='none',
                marker='o',
                markersize=5,
                color=ink,
                mfc='white',
                label=st['run_stopped'],
            )
        )
    if any_infeasible:
        handles.append(
            Line2D(
                [],
                [],
                linestyle='none',
                marker='x',
                markersize=6,
                color=ink,
                label=st['infeasible'],
            )
        )
    handles.append(
        Line2D([], [], marker='D', markersize=7, color=ink, label=st['mean_std'])
    )
    if any_off_scale:
        handles.append(
            Line2D(
                [],
                [],
                linestyle='none',
                marker='^',
                markersize=8,
                color=ink,
                label=st['off_scale'],
            )
        )
    if any_ref:
        handles.append(reference_handle(gc))
    finish(fig, handles, out_path, gc.get('legend_ncol'))
