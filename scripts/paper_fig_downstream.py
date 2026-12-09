"""Paper figures: the downstream strategies of one model, from their best epochs (paper Secs. 5.2 and 5.3).

``summary``   per strategy (horizontal axis), the lowest validation cross-entropy of every run (faint points) and
              the mean ± standard deviation over seeds, without and with dropout side by side (marker shape); a
              mean above the y range is drawn as a triangle on the top edge with its value.
``geometry``  one point per run: its lowest validation cross-entropy against a latent metric at that same epoch,
              one panel per metric; colour = pretraining, marker = strategy, open marker = dropout.  The Spearman
              rank correlation of each panel (all runs, and per dropout setting) goes to stdout and to
              ``<filename>_correlation.csv``, the per-run values to ``<filename>_runs.csv``.

Both draw the GN2 reference (trained on the same jets) as its mean (dashed) and a ± standard-deviation band.
Every word on the figures comes from the config's ``texts``; a missing or unknown key is an error.

Usage::

    python scripts/paper_fig_downstream.py --config paper/figure_configs/fig_downstream_small_RC.yaml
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


def plot_summary(runs: list[pfc.Run], ref: np.ndarray, cfg: dict) -> list[Path]:
    """The strategy summary (see the module docstring)."""
    fc, texts = cfg['summary'], cfg['texts']
    ts = texts['summary']
    pfc.check_keys(ts, {'ylabel', 'off_scale', 'run'}, 'texts.summary')
    ce = cfg['columns']['ce']
    ylim = fc['ylim']
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=fc['figsize'], layout='constrained')
    pfc.draw_reference(ax, ref, cfg)
    rows = []
    cases = list(cfg['cases'])
    for i, case in enumerate(cases):
        st = pfc.style_of(cfg, case)
        for setting, dm in cfg['dropout'].items():
            vals = np.array(
                [
                    pfc.best_row(r, ce)[ce]
                    for r in runs
                    if r.case == case and r.dropout == setting
                ]
            )
            if vals.size == 0:
                continue
            x = i + dm['offset']
            xs = x + rng.uniform(-fc['jitter'], fc['jitter'], vals.size)
            ax.plot(xs, vals, ls='none', color=st['colour'], **fc['run_marker'])
            mean, std = vals.mean(), vals.std(ddof=1) if vals.size > 1 else 0.0
            face = st['colour'] if dm['filled'] else 'white'
            if mean > ylim[1]:
                ax.plot(
                    x,
                    ylim[1],
                    ls='none',
                    marker='^',
                    color=st['colour'],
                    mfc=face,
                    clip_on=False,
                )
                ax.annotate(
                    pfc.fmt(ts['off_scale'], mean=mean),
                    (x, ylim[1]),
                    xytext=(0, 5),
                    textcoords='offset points',
                    ha='center',
                    fontsize='x-small',
                    annotation_clip=False,
                )
            else:
                ax.errorbar(
                    x,
                    mean,
                    yerr=std,
                    marker=dm['marker'],
                    color=st['colour'],
                    mfc=face,
                    capsize=2,
                    lw=1.0,
                    zorder=3,
                )
            rows.append(
                {
                    'case': case,
                    'dropout': setting,
                    'n': vals.size,
                    'mean': mean,
                    'std': std,
                    'min': vals.min(),
                    'max': vals.max(),
                }
            )
    strategies = [cfg['cases'][c]['strategy'] for c in cases]
    for i in range(1, len(cases)):
        if strategies[i] != strategies[i - 1]:
            ax.axvline(i - 0.5, color='0.8', lw=0.6, zorder=0)
    ax.set_ylim(ylim)
    ax.set_xlim(-0.6, len(cases) - 0.4)
    ax.set_xticks(range(len(cases)), [texts['case'][c] for c in cases])
    ax.tick_params(axis='x', length=0)
    ax.grid(axis='x', visible=False)
    ax.set_ylabel(ts['ylabel'])
    handles = [
        Line2D(
            [],
            [],
            ls='none',
            marker=dm['marker'],
            color='0.2',
            mfc='0.2' if dm['filled'] else 'white',
        )
        for dm in cfg['dropout'].values()
    ]
    labels = [texts['dropout'][d] for d in cfg['dropout']]
    handles += [
        Line2D([], [], ls='none', color='0.2', **fc['run_marker']),
        pfc.reference_handle(cfg),
    ]
    labels += [ts['run'], texts['reference']]
    fig.legend(handles, labels, loc='outside lower center', ncol=len(labels))
    out = Path(cfg['out_dir'])
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / f'{fc["filename"]}.csv', index=False)
    return pfc.save(fig, out, fc['filename'], cfg['formats'])


def plot_geometry(runs: list[pfc.Run], ref: np.ndarray, cfg: dict) -> list[Path]:
    """Lowest validation cross-entropy against latent metrics at the same epoch, one point per run."""
    fc, texts = cfg['geometry'], cfg['texts']
    tg = texts['geometry']
    pfc.check_keys(tg, {'ylabel', 'xlabel'}, 'texts.geometry')
    pfc.check_keys(tg['xlabel'], fc['panels'], 'texts.geometry.xlabel')
    ce = cfg['columns']['ce']
    fig, axes = plt.subplots(
        1,
        len(fc['panels']),
        figsize=fc['figsize'],
        sharey=True,
        squeeze=False,
        layout='constrained',
    )
    per_run, corr = [], []
    for ax, key in zip(axes[0], fc['panels']):
        column = cfg['columns'][key]
        pfc.draw_reference(ax, ref, cfg)
        for r in runs:
            best = pfc.best_row(r, ce)
            st = pfc.style_of(cfg, r.case)
            filled = cfg['dropout'][r.dropout]['filled']
            ax.plot(
                best[column],
                best[ce],
                ls='none',
                marker=st['marker'],
                color=st['colour'],
                mfc=st['colour'] if filled else 'white',
                **fc['marker'],
            )
            per_run.append(
                {
                    'case': r.case,
                    'dropout': r.dropout,
                    'seed': r.seed,
                    'epoch': best.name,
                    'metric': key,
                    'value': best[column],
                    'ce': best[ce],
                }
            )
        ax.set_xlabel(tg['xlabel'][key])
        ax.set_ylim(fc['ylim'])
        sel = pd.DataFrame([p for p in per_run if p['metric'] == key])
        for setting in [None, *cfg['dropout']]:
            part = sel if setting is None else sel[sel['dropout'] == setting]
            rho = pfc.spearman(part['value'], part['ce'])
            corr.append(
                {
                    'metric': key,
                    'dropout': setting or 'all',
                    'n': len(part),
                    'spearman': rho,
                }
            )
            print(f'spearman {key} / {setting or "all"}: {rho:+.3f} (n = {len(part)})')
    axes[0][0].set_ylabel(tg['ylabel'])
    grey = '0.35'
    handles = [
        Line2D([], [], ls='none', marker='s', color=c) for c in cfg['colours'].values()
    ]
    labels = [texts['pretraining'][p] for p in cfg['colours']]
    handles += [
        Line2D([], [], ls='none', marker=m, color=grey) for m in cfg['markers'].values()
    ]
    labels += [texts['strategy'][s] for s in cfg['markers']]
    handles += [
        Line2D(
            [],
            [],
            ls='none',
            marker='o',
            color=grey,
            mfc=grey if dm['filled'] else 'white',
        )
        for dm in cfg['dropout'].values()
    ]
    labels += [texts['dropout'][d] for d in cfg['dropout']]
    handles.append(pfc.reference_handle(cfg))
    labels.append(texts['reference'])
    fig.legend(handles, labels, loc='outside lower center', ncol=fc['legend_ncol'])
    out = Path(cfg['out_dir'])
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_run).to_csv(out / f'{fc["filename"]}_runs.csv', index=False)
    pd.DataFrame(corr).to_csv(out / f'{fc["filename"]}_correlation.csv', index=False)
    return pfc.save(fig, out, fc['filename'], cfg['formats'])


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
    plot_summary(runs, ref, cfg)
    plot_geometry(runs, ref, cfg)


if __name__ == '__main__':
    main()
