"""Paper figure: the pretraining of one model, epoch by epoch on validation jets (paper Sec. 5.1).

A grid of panels: one column per embedding (track embeddings, jet-feature embedding, global jet embedding), one row
per quantity of that embedding (its contrastive loss, its effective rank, its uniformity).  One colour per recipe
(P0 / P1 / P2): the mean over the recipe's seeds and a band of ± its standard error, at the epochs every seed
reached.  The seeds listed as ``damaged`` (a loss spike or a divergence) are left out of the mean and drawn as thin
lines.  An embedding a recipe does not train (``untrained``: P0 leaves the aggregator at its random weights) is
drawn dashed; a metric a recipe does not log (P0 has no jet-contrastive loss, P2 no per-object losses) is not drawn.
The y range of each panel follows the mean curves, so a damaged seed may leave it.

Also writes ``<filename>_last_epoch.csv``: the mean, standard error and number of seeds of every plotted curve at
its last epoch (the numbers of the paper's pretraining table).

Usage::

    python scripts/paper_fig_pretrain.py --config paper/figure_configs/fig_pretrain_small_RC.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import paper_figures_common as pfc  # noqa: E402

from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

plt = pfc.plt
TEXT_KEYS = {'column', 'ylabel', 'xlabel', 'recipe', 'band', 'damaged', 'untrained'}


def read_recipes(cfg: dict) -> dict[str, dict[int, pd.DataFrame]]:
    """Per recipe, the per-epoch validation table of every seed.

    Raises:
        KeyError: a seed listed as damaged has no run.
    """
    tables = {}
    for name, spec in cfg['recipes'].items():
        runs = {pfc.seed_of(d): d for d in pfc.seed_dirs(cfg['stage'], spec['cell'])}
        unknown = sorted(set(spec['damaged']) - set(runs))
        if unknown:
            raise KeyError(f'recipes.{name}.damaged: no run for seed(s) {unknown}')
        tables[name] = {
            s: pfc.val_table(d, cfg['epoch_offset']) for s, d in runs.items()
        }
    return tables


def _curves(
    per_seed: dict[int, pd.DataFrame], column: str, where: str
) -> dict[int, pd.Series]:
    """The column of every seed; empty when no seed logs it, an error when only some do."""
    have = {s: t[column] for s, t in per_seed.items() if column in t}
    if have and len(have) != len(per_seed):
        raise KeyError(f'{where}: {column} is logged by seeds {sorted(have)} only')
    return have


def plot(cfg: dict) -> list[Path]:
    """Draw the figure of the ``pretrain:`` config block and write it in every format."""
    texts = cfg['texts']
    check = pfc.check_keys
    check(texts, TEXT_KEYS, 'pretrain.texts')
    check(texts['column'], cfg['embeddings'], 'pretrain.texts.column')
    check(texts['ylabel'], cfg['rows'], 'pretrain.texts.ylabel')
    check(texts['recipe'], cfg['recipes'], 'pretrain.texts.recipe')
    tables = read_recipes(cfg)
    rows, embeddings = list(cfg['rows']), cfg['embeddings']
    fig, axes = plt.subplots(
        len(rows),
        len(embeddings),
        figsize=cfg['figsize'],
        sharex=True,
        squeeze=False,
        layout='constrained',
    )
    last = []
    for r, row in enumerate(rows):
        for c, emb in enumerate(embeddings):
            ax = axes[r][c]
            column = cfg['rows'][row].format(embedding=emb)
            damaged = []
            for name, spec in cfg['recipes'].items():
                curves = _curves(tables[name], column, f'recipes.{name}')
                if not curves:
                    continue
                healthy = [v for s, v in curves.items() if s not in spec['damaged']]
                m = pfc.mean_sem(healthy)
                ls = '--' if emb in spec['untrained'] else '-'
                ax.fill_between(
                    m.index,
                    m['mean'] - m['sem'],
                    m['mean'] + m['sem'],
                    color=spec['colour'],
                    alpha=cfg['band_alpha'],
                    lw=0,
                )
                ax.plot(m.index, m['mean'], color=spec['colour'], ls=ls)
                damaged += [
                    (spec['colour'], v)
                    for s, v in curves.items()
                    if s in spec['damaged']
                ]
                end = m.iloc[-1]
                last.append(
                    {
                        'recipe': name,
                        'embedding': emb,
                        'row': row,
                        'epoch': m.index[-1],
                        'mean': end['mean'],
                        'sem': end['sem'],
                        'n': int(end['n']),
                    }
                )
            ax.set_autoscale_on(False)  # the y range follows the means only
            for colour, curve in damaged:
                ax.plot(curve.index, curve, color=colour, **cfg['damaged_line'])
            lim = cfg['ylim'].get(f'{row}/{emb}')
            if lim:
                ax.set_ylim(lim)
            ax.grid(axis='x', visible=False)
        axes[r][0].set_ylabel(texts['ylabel'][row])
    for c, emb in enumerate(embeddings):
        axes[0][c].set_title(texts['column'][emb])
        axes[-1][c].set_xlabel(texts['xlabel'])
    handles = [Line2D([], [], color=s['colour']) for s in cfg['recipes'].values()]
    labels = [texts['recipe'][n] for n in cfg['recipes']]
    handles += [
        Patch(color='0.6', alpha=cfg['band_alpha'], lw=0),
        Line2D([], [], color='0.4', **cfg['damaged_line']),
        Line2D([], [], color='0.4', ls='--'),
    ]
    labels += [texts['band'], texts['damaged'], texts['untrained']]
    fig.legend(handles, labels, loc='outside lower center', ncol=len(labels))
    out = Path(cfg['out_dir'])
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(last).to_csv(out / f'{cfg["filename"]}_last_epoch.csv', index=False)
    return pfc.save(fig, out, cfg['filename'], cfg['formats'])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    cfg = pfc.load_config(args.config, 'pretrain')
    pfc.apply_style(cfg['style'])
    plot(cfg)


if __name__ == '__main__':
    main()
