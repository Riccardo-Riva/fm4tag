"""Per-flavour embedding metrics (from scripts/label_embeddings.py --metrics), one figure per training and metric.

Each figure has one panel per embedding (``layout``: rows x columns, default one row; the panels of a column share
the x axis, the model names go under the bottom row).  On the x axis the models (cases), the tick marks on the
borders between them and the names centred under each (with the pretraining the runs start from, if any);
``separate_before`` draws a solid line before the listed models.  Within a model one column per flavour group
(``all`` included): mean ± std over the model's runs that are not outliers (``runs.csv``), the single runs faint
behind it.  With ``shared_y`` a panel has the same y range in every training's figure.  Writes
``<training>_<metric>.png`` and ``summary.csv`` (mean, std, runs kept) to the plot ``out_dir``.

  python scripts/plot_label_embeddings.py --config experiments/2026-11_four-way-jc-dropout/configs/label_embeddings.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

KEYS = ['training', 'metric', 'embedding', 'case', 'group']


def summarise(metrics: pd.DataFrame) -> pd.DataFrame:
    """Mean, sample std and count over the runs that are not outliers, per training, metric, embedding, case, group."""
    kept = metrics[~metrics.outlier.astype(bool)]
    return kept.groupby(KEYS).value.agg(['mean', 'std', 'count']).reset_index()


def shared_ylims(metrics: pd.DataFrame, summary: pd.DataFrame, pad: float) -> dict:
    """``{(metric, embedding): (low, high)}`` holding every kept run and every mean ± std of every training."""
    kept = metrics[~metrics.outlier.astype(bool)]
    low = pd.concat([kept.groupby(['metric', 'embedding']).value.min(),
                     (summary['mean'] - summary['std'].fillna(0)).groupby([summary.metric, summary.embedding]).min()],
                    axis=1).min(axis=1)  # fmt: skip
    high = pd.concat([kept.groupby(['metric', 'embedding']).value.max(),
                      (summary['mean'] + summary['std'].fillna(0)).groupby([summary.metric, summary.embedding]).max()],
                     axis=1).max(axis=1)  # fmt: skip
    span = high - low
    return {
        key: (low[key] - pad * span[key], high[key] + pad * span[key])
        for key in low.index
    }


def case_label(case: str, runs: pd.DataFrame, texts: dict) -> str:
    """The model's tick label: its name, the pretraining its runs start from (if any), runs kept / listed."""
    sel = runs[runs.case == case]
    kinds = sorted(set(sel.pretraining.fillna('')) - {''})
    fields = {
        'case': texts['case'][case],
        'kept': int((~sel.outlier.astype(bool)).sum()),
        'total': len(sel),
    }
    if kinds:
        pretraining = ' / '.join(texts['pretraining'][k] for k in kinds)
        return texts['case_tick_pretrained'].format(pretraining=pretraining, **fields)
    return texts['case_tick'].format(**fields)


def plot_metric(
    metric: str, training: str, metrics: pd.DataFrame, summary: pd.DataFrame, runs: pd.DataFrame, pc: dict,
    ylims: dict | None = None, n: int | None = None,
) -> plt.Figure:  # fmt: skip
    """One figure: a panel per embedding, the models on x, the flavour groups side by side within a model."""
    texts = pc['texts']
    cases, groups = list(pc['cases']), list(pc['groups'])
    offsets = (np.arange(len(groups)) - (len(groups) - 1) / 2) * pc['group_offset']
    runs = runs[runs.training == training]
    kept_runs = metrics[
        ~metrics.outlier.astype(bool)
        & (metrics.metric == metric)
        & (metrics.training == training)
    ]
    summary = summary[(summary.metric == metric) & (summary.training == training)]
    rng = np.random.default_rng(0)  # jitter of the single runs only

    rows, cols = pc.get('layout', [1, len(pc['panels'])])
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=pc['figsize'],
        layout='constrained',
        sharex=True,
        squeeze=False,
    )
    for ax, emb in zip(axes.flat, pc['panels']):
        for i, case in enumerate(cases):
            for j, group in enumerate(groups):
                style = pc['groups'][group]
                x = i + offsets[j]
                values = kept_runs.query(
                    'embedding == @emb and case == @case and group == @group'
                ).value
                ax.scatter(
                    x + rng.uniform(-pc['jitter'], pc['jitter'], len(values)),
                    values,
                    s=pc['run_marker']['size'] ** 2,
                    marker=style['marker'],
                    color=style['colour'],
                    alpha=pc['run_marker']['alpha'],
                    linewidths=0,
                    zorder=2,
                )
                row = summary.query(
                    'embedding == @emb and case == @case and group == @group'
                )
                if row.empty:
                    continue
                ax.errorbar(
                    x,
                    row['mean'].iloc[0],
                    yerr=row['std'].iloc[0],
                    fmt=style['marker'],
                    color=style['colour'],
                    markersize=pc['mean_marker_size'],
                    markeredgecolor='white',
                    markeredgewidth=1.0,
                    elinewidth=1.2,
                    capsize=3,
                    zorder=3,
                )
        # Major ticks on the borders between models (no label), names on unmarked minor ticks at the centres,
        # under the bottom row only (the panels of a column share the x axis).
        ax.set_xticks(np.arange(len(cases) + 1) - 0.5, [])
        names = [
            case_label(c, runs, texts) if ax.get_subplotspec().is_last_row() else ''
            for c in cases
        ]
        ax.set_xticks(range(len(cases)), names, minor=True)
        for case in pc.get(
            'separate_before', []
        ):  # a solid line between groups of models
            ax.axvline(
                cases.index(case) - 0.5, color=pc['ink'], linewidth=1.0, zorder=1
            )
        ax.tick_params(axis='x', which='major', length=pc['border_tick_length'])
        ax.tick_params(axis='x', which='minor', length=0)
        plt.setp(
            ax.get_xticklabels(minor=True),
            rotation=pc['tick_rotation'],
            ha='right',
            rotation_mode='anchor',
        )
        ax.set_xlim(-0.5, len(cases) - 0.5)
        if ylims and (metric, emb) in ylims:
            ax.set_ylim(*ylims[(metric, emb)])
        ax.set_title(
            texts['panel'][emb], fontsize=pc['fontsize']['panel'], color=pc['ink']
        )
        ax.set_ylabel(texts['ylabel'][metric], color=pc['ink'])
        ax.grid(axis='y', color='#dddddd', linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)

    handles = [
        Line2D([], [], marker=pc['groups'][g]['marker'], color=pc['groups'][g]['colour'], linestyle='none',
               markersize=pc['mean_marker_size'], label=texts['group'][g])
        for g in groups
    ]  # fmt: skip
    # Below the panels by default: above, the legend and the two-line title overlap.
    fig.legend(handles=handles, loc=pc['legend_loc'], ncol=len(handles), frameon=False)
    title = texts['suptitle'][metric].format(training=texts['training'][training], n=n)
    fig.suptitle(title, fontsize=pc['fontsize']['suptitle'], color=pc['ink'])
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    lc, pc = cfg['label_embeddings'], cfg['label_embeddings_plot']
    data_dir = Path(lc['out_dir'])

    metrics = pd.read_csv(data_dir / 'metrics.csv')
    runs = pd.read_csv(data_dir / 'runs.csv', index_col='run')
    summary = summarise(metrics)
    ylims = shared_ylims(metrics, summary, pc['ylim_pad']) if pc['shared_y'] else None
    out_dir = Path(pc['out_dir'])
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / 'summary.csv', index=False)
    for training in pc['trainings']:
        for metric in pc['metrics']:
            fig = plot_metric(
                metric, training, metrics, summary, runs, pc, ylims, lc['n_per_group']
            )
            path = out_dir / f'{training}_{metric}.png'
            fig.savefig(path, dpi=pc['dpi'])
            plt.close(fig)
            print(f'wrote {path}')
    print(f'excluded (outliers): {list(runs.index[runs.outlier.astype(bool)])}')


if __name__ == '__main__':
    main()
