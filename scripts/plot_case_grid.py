"""Cases side by side in each group of runs ("training"), e.g. CE, CE + JC, CE + dropout, CE + JC + dropout in each
kind of training: the lowest validation CE of every run, and the losses and embedding metrics epoch by epoch.

``case_grid.trainings`` lists, per training, the run cells of each case (``cells``: case -> cell names; every
``<stage>/<cell>/seed_*`` is one run).  Each run's own ``.hydra`` config is checked against where it is listed: its
encoder (``plot_arm_epochs.classify``: scratch / finetune / frozen), whether its jet-contrastive weight and its
aggregator feed-forward dropout are > 0, and optionally its pretraining (p0 / p1 / p2 / none).  Each of these is set
either by the training or by the case (never both); every case must have ``runs`` runs.  A run without a
``completed`` ``run_info.yaml`` was stopped before its last epoch, or is still running: it is kept, and drawn with an
open marker in the summary figures.

Figures (every word comes from ``case_grid.texts``; a missing key is an error):

  summary_figures   one panel per kind of training, the four cases side by side: the lowest validation CE of each
                    run (small marker) and the mean ± sample std of the case (large marker; the numbers are printed
                    at the bottom of the panel, an arrow at the top marks a mean above the plotted range)
  epoch_figures     per kind of training, ``<training>_<name>.png``: one panel per metric, every run one line in
                    its case's colour, a star at the epoch of the run's lowest validation CE

plus ``runs.csv`` (one row per run) and ``cases.csv`` (n, mean, std, min, max of the lowest validation CE per case).

``reference`` (optional) draws a reference model's level, read from its own logs: the mean ± sample std of the lowest
``column`` value of every ``metrics.csv`` matching ``metrics_glob``, as a line and a band in the summary panels and the
``panel`` epoch panel(s) (a key or a list) of the ``trainings`` it is listed for (those whose CE is computed the
same way).  ``legend_ncol`` (optional) sets the legend's columns (default: all entries on one row).

Usage::

    python scripts/plot_case_grid.py --config experiments/2026-11_four-way-jc-dropout/configs/case_grid.yaml
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml
from omegaconf import OmegaConf

# PNG only, never a GUI window (a dead X11 forward would hang plt.subplots()).
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402 -- after use()
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import plot_arm_epochs as pae  # noqa: E402 -- run config, arm metadata, star style
import plot_val_curves as pvc  # noqa: E402 -- metric readers


REQUIRED = ('encoder', 'jet_contrastive', 'dropout')
OPTIONAL = ('pretraining',)  # p0 / p1 / p2 / none; not checked when not given


def expected(tc: dict, case: dict) -> dict:
    """What a run listed under this training and case must be: each key set by the training or by the case."""
    keys = REQUIRED + OPTIONAL
    both = {k for k in keys if k in tc and k in case}
    if both:
        raise ValueError(f'{sorted(both)}: set by both the training and the case')
    spec = {k: tc[k] for k in keys if k in tc} | {k: case[k] for k in keys if k in case}
    missing = set(REQUIRED) - spec.keys()
    if missing:
        raise ValueError(f'{sorted(missing)}: set by neither the training nor the case')
    return spec


def check_run(run_dir: Path, spec: dict) -> dict:
    """Metadata of one run; raises if its config disagrees with ``spec`` (from :func:`expected`)."""
    meta = pae.classify(run_dir)
    dropout = float(pae.run_config(run_dir).aggregator.ff_dropout)
    found = {
        'encoder': meta['encoder'],
        'jet_contrastive': meta['jet_contrastive'] > 0,
        'dropout': dropout > 0,
        'pretraining': meta['pretraining'] or 'none',
    }
    wanted = {
        k: bool(v) if k in ('jet_contrastive', 'dropout') else v
        for k, v in spec.items()
    }
    found = {k: found[k] for k in wanted}
    if found != wanted:
        raise ValueError(f'{run_dir}: its config gives {found}, listed as {wanted}')
    return meta


def load_runs(gc: dict) -> pd.DataFrame:
    """Every listed run, with its lowest validation CE and that epoch."""
    offset = int(gc['epoch_offset'])
    rows = []
    for training, tc in gc['trainings'].items():
        for case, cells in tc['cells'].items():
            run_dirs = [
                run_dir
                for stage in tc['stages']
                for cell in cells
                for run_dir in sorted((Path(stage) / cell).glob('seed_*'))
            ]
            if len(run_dirs) != int(tc['runs']):
                raise ValueError(
                    f'{training} / {case}: {len(run_dirs)} runs, expected {tc["runs"]}'
                )
            spec = expected(tc, gc['cases'][case])
            for run_dir in run_dirs:
                meta = check_run(run_dir, spec)
                info_file = run_dir / 'run_info.yaml'
                info = (
                    yaml.safe_load(info_file.read_text())
                    if info_file.exists()
                    else None
                ) or {}
                val = pvc.read_metric(
                    pvc.find_metrics(run_dir), gc['columns']['val_ce']
                )
                best = val.loc[val['value'].idxmin()]
                rows.append(
                    {
                        'training': training,
                        'case': case,
                        'cell': run_dir.parent.name,
                        'seed': meta['seed'],
                        'pretraining': meta['pretraining'] or '',
                        'completed': info.get('status') == 'completed',
                        'epochs_run': len(val),
                        'best_val_ce': float(best['value']),
                        'best_epoch': int(best['epoch']) + offset,
                        'run_dir': str(run_dir),
                    }
                )
    return pd.DataFrame(rows)


def case_table(runs: pd.DataFrame) -> pd.DataFrame:
    """n, completed runs, mean, sample std, min and max of the lowest validation CE per training and case."""
    g = runs.groupby(['training', 'case'], sort=False)
    table = g['best_val_ce'].agg(['count', 'mean', 'std', 'min', 'max'])
    table.insert(1, 'completed', g['completed'].sum())
    table.insert(
        0, 'pretraining', g['pretraining'].agg(lambda s: '/'.join(sorted(set(s))))
    )
    return table.reset_index()


def case_label(runs: pd.DataFrame, texts: dict, training: str, case: str) -> str:
    """The case's name, plus the pretraining its runs started from (from their own configs) when they have one."""
    sel = (runs['training'] == training) & (runs['case'] == case)
    kinds = sorted(set(runs.loc[sel, 'pretraining']) - {''})
    if not kinds:
        return texts['case'][case]
    return texts['case_pretrained'].format(
        case=texts['case'][case],
        pretraining=' / '.join(texts['pretraining'][k] for k in kinds),
    )


def reference_level(rc: dict) -> tuple[float, float, int]:
    """Mean, sample std and number of runs of the reference's lowest ``rc['column']`` value."""
    files = sorted(glob.glob(rc['metrics_glob']))
    if not files:
        raise FileNotFoundError(f'reference: no file matches {rc["metrics_glob"]}')
    best = np.array([pd.read_csv(f)[rc['column']].dropna().min() for f in files])
    return float(best.mean()), float(best.std(ddof=1)), len(best)


def draw_reference(ax, ref: tuple[float, float, int], rc: dict) -> None:
    """The reference's mean as a line and its ± std as a band, behind the runs."""
    mean, std, _ = ref
    ax.axhspan(
        mean - std,
        mean + std,
        color=rc['colour'],
        alpha=float(rc['band_alpha']),
        lw=0,
        zorder=0,
    )
    ax.axhline(
        mean, color=rc['colour'], linestyle=rc['linestyle'], linewidth=1.2, zorder=1
    )


def reference_handle(gc: dict) -> Line2D:
    rc = gc['reference']
    return Line2D(
        [],
        [],
        color=rc['colour'],
        linestyle=rc['linestyle'],
        label=gc['texts']['reference'],
    )


def plot_summary(runs: pd.DataFrame, gc: dict, name: str, ref, out_path: Path) -> None:
    """One panel per kind of training: the lowest validation CE of every run and the mean ± std of each case."""
    fc, texts = gc['summary_figures'][name], gc['texts']
    st = texts['summary']
    ylim = fc.get('ylim')
    trainings = fc['trainings']
    fig, axes = plt.subplots(
        1, len(trainings), figsize=tuple(fc['figsize']), sharey=True, squeeze=False
    )
    any_stopped = any_off_scale = any_ref = False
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
            for x, run in zip(xs, sel.itertuples()):
                ax.plot(
                    x,
                    run.best_val_ce,
                    linestyle='none',
                    marker='o',
                    markersize=float(gc['run_marker']['size']),
                    color=cc['colour'],
                    mfc=cc['colour'] if run.completed else 'white',
                    alpha=float(gc['run_marker']['alpha']),
                    zorder=2,
                )
                any_stopped |= not run.completed
            mean, std = sel['best_val_ce'].mean(), sel['best_val_ce'].std(ddof=1)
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


def plot_epochs(
    runs: pd.DataFrame, gc: dict, training: str, name: str, ref, out_path: Path
) -> None:
    """One panel per metric of ``epoch_figures.<name>``, every run of ``training`` one line."""
    ec, texts = gc['epoch_figures'][name], gc['texts']
    offset = int(gc['epoch_offset'])
    ylims = {**gc.get('panel_ylim', {}), **gc['trainings'][training].get('ylim', {})}
    nrows, ncols = ec['layout']
    fig, axes = plt.subplots(
        nrows, ncols, figsize=tuple(ec['figsize']), sharex=True, squeeze=False
    )
    flat = axes.flatten()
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
    handles = [
        Line2D(
            [],
            [],
            color=c['colour'],
            linewidth=2.0,
            label=case_label(runs, texts, training, k).replace('\n', ' '),
        )
        for k, c in gc['cases'].items()
    ]
    handles.append(
        Line2D(
            [],
            [],
            label=texts['best_epoch'],
            **pae.star_style(gc['ink'], gc['best_marker']),
        )
    )
    if with_ref:
        handles.append(reference_handle(gc))
    finish(fig, handles, out_path, gc.get('legend_ncol'))


def finish(fig, handles: list[Line2D], out_path: Path, ncol: int | None = None) -> None:
    """Legend under the panels, save.  No figure title or footnote: the explanation goes with the figure, not in it."""
    fig.tight_layout()
    fig.legend(
        handles=handles,
        loc='upper center',
        bbox_to_anchor=(0.5, 0.0),
        ncol=ncol or len(handles),
        frameon=False,
        fontsize=9,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out_path}')


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--config', type=Path, required=True, help='YAML config')
    args = parser.parse_args()

    gc = OmegaConf.to_container(OmegaConf.load(args.config)['case_grid'], resolve=True)
    out_dir = Path(gc['out_dir'])
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(gc)
    runs.to_csv(out_dir / 'runs.csv', index=False)
    table = case_table(runs)
    table.to_csv(out_dir / 'cases.csv', index=False, float_format='%.4f')
    print(table.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    ref = reference_level(gc['reference']) if gc.get('reference') else None
    if ref:
        print(f'reference: {ref[0]:.4f} ± {ref[1]:.4f} over {ref[2]} runs')

    for name, fc in gc['summary_figures'].items():
        plot_summary(runs, gc, name, ref, out_dir / fc['filename'])
    for training in gc['trainings']:
        for name in gc['epoch_figures']:
            plot_epochs(
                runs, gc, training, name, ref, out_dir / f'{training}_{name}.png'
            )


if __name__ == '__main__':
    main()
