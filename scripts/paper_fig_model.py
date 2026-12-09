"""Paper figure: the model and where its losses act (paper Fig. 1), drawn from the boxes, arrows and labels of the
config.

Coordinates are in diagram units (``xlim`` / ``ylim``) with equal aspect, so the figure height follows from its
width.  A box is a rounded rectangle given by its centre ``xy``, size ``wh`` and a ``style``; an arrow joins two
boxes from the side of the first to the side of the second (``sides``, else right -> left when the boxes are side by
side and bottom -> top / top -> bottom when they are stacked), optionally with a ``connection`` (matplotlib
connection style, e.g. an elbow) and a label at its middle; a label is free text at a point.  Every word comes from
the config's ``texts`` (one key per box, per labelled arrow and per label); a missing or unknown key is an error.

Usage::

    python scripts/paper_fig_model.py --config paper/figure_configs/fig_model.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paper_figures_common as pfc  # noqa: E402

from matplotlib.patches import FancyBboxPatch  # noqa: E402

plt = pfc.plt


def anchor(box: dict, side: str) -> tuple[float, float]:
    """The middle of one side (``left``, ``right``, ``top``, ``bottom``) of a box."""
    (x, y), (w, h) = box['xy'], box['wh']
    return {
        'left': (x - w / 2, y),
        'right': (x + w / 2, y),
        'top': (x, y + h / 2),
        'bottom': (x, y - h / 2),
    }[side]


def default_sides(a: dict, b: dict) -> tuple[str, str]:
    """Right -> left for boxes side by side, bottom -> top (or top -> bottom) for stacked ones."""
    dx, dy = b['xy'][0] - a['xy'][0], b['xy'][1] - a['xy'][1]
    if abs(dx) >= abs(dy):
        return ('right', 'left') if dx > 0 else ('left', 'right')
    return ('top', 'bottom') if dy > 0 else ('bottom', 'top')


def required_texts(cfg: dict) -> set[str]:
    """One text per box, per labelled arrow and per free label."""
    keys = set(cfg['boxes']) | set(cfg['labels'])
    keys |= {a['label'] for a in cfg['arrows'] if a.get('label')}
    return keys


def plot(cfg: dict) -> list[Path]:
    """Draw the diagram of the ``model_diagram:`` config block and write it in every format."""
    texts, boxes, styles = cfg['texts'], cfg['boxes'], cfg['styles']
    pfc.check_keys(texts, required_texts(cfg), 'model_diagram.texts')
    (x0, x1), (y0, y1) = cfg['xlim'], cfg['ylim']
    width = cfg['width']
    fig = plt.figure(figsize=(width, width * (y1 - y0) / (x1 - x0)))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect('equal')
    ax.axis('off')
    for key, box in boxes.items():
        st = styles[box['style']]
        (x, y), (w, h) = box['xy'], box['wh']
        ax.add_patch(
            FancyBboxPatch(
                (x - w / 2, y - h / 2),
                w,
                h,
                boxstyle=f'round,pad=0,rounding_size={cfg["rounding"]}',
                facecolor=st['face'],
                edgecolor=st['edge'],
                linewidth=st['lw'],
            )
        )
        ax.text(
            x,
            y,
            texts[key],
            ha='center',
            va='center',
            color=st['text'],
            fontsize=st['size'],
        )
    for arrow in cfg['arrows']:
        a, b = boxes[arrow['from']], boxes[arrow['to']]
        side_a, side_b = arrow.get('sides') or default_sides(a, b)
        start, end = anchor(a, side_a), anchor(b, side_b)
        st = cfg['arrow_styles'][arrow.get('style', 'flow')]
        ax.annotate(
            '',
            xy=end,
            xytext=start,
            arrowprops={
                'arrowstyle': st['arrowstyle'],
                'mutation_scale': st['mutation_scale'],
                'color': st['colour'],
                'lw': st['lw'],
                'shrinkA': 0,
                'shrinkB': 0,
                'connectionstyle': arrow.get('connection', 'arc3'),
            },
        )
        if arrow.get('label'):
            dx, dy = arrow.get('label_offset', [0, 0])
            ax.text(
                (start[0] + end[0]) / 2 + dx,
                (start[1] + end[1]) / 2 + dy,
                texts[arrow['label']],
                ha='center',
                va='bottom',
                **cfg['arrow_label'],
            )
    for key, label in cfg['labels'].items():
        ax.text(*label['xy'], texts[key], **label.get('kwargs', {}))
    return pfc.save(fig, cfg['out_dir'], cfg['filename'], cfg['formats'])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    cfg = pfc.load_config(args.config, 'model_diagram')
    pfc.apply_style(cfg['style'])
    plot(cfg)


if __name__ == '__main__':
    main()
