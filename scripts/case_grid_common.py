"""Pieces shared by the case-grid figures (``plot_case_grid.py``): case labels, the reference level, the legend."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import pandas as pd

# PNG only, never a GUI window (a dead X11 forward would hang plt.subplots()).
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402 -- after use()
from matplotlib.lines import Line2D  # noqa: E402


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
