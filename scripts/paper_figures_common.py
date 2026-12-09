"""Shared helpers of the paper figures (``scripts/paper_fig_*.py``).

Config and texts (every word on a paper figure comes from the ``texts`` of its config; a missing or an unknown key
is an error), run discovery and per-epoch validation metrics, means over seeds, the GN2 reference, the downstream
runs of one stage, and the paper style.
"""

from __future__ import annotations

import glob
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

# PDF / PNG only, never a GUI window (a dead X11 forward would hang plt.subplots()).
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402 -- after use()
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

SEED_DIR = re.compile(r'^seed_(\d+)$')


class _Keep(dict):
    """``format_map`` namespace that leaves an unknown ``{name}`` as typed (mathtext braces)."""

    def __missing__(self, key: str) -> str:
        return '{' + key + '}'


def fmt(template: str, **fields) -> str:
    """Fill the ``{name}`` placeholders of a text; unknown names stay as typed."""
    return template.format_map(_Keep(fields))


def load_config(path: str | Path, block: str) -> dict:
    """The ``block`` of a YAML config as plain Python, interpolations resolved.

    Raises:
        KeyError: the file has no such block.
    """
    cfg = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if block not in cfg:
        raise KeyError(f'{path}: no `{block}:` block (it has {sorted(cfg)})')
    return cfg[block]


def check_keys(given: dict, required, where: str) -> None:
    """Raise unless ``given`` has exactly the ``required`` keys (a missing one, or a typo).

    Raises:
        KeyError: a required key is missing or an unknown key is present.
    """
    missing = sorted(set(required) - set(given))
    unknown = sorted(set(given) - set(required))
    if missing or unknown:
        raise KeyError(f'{where}: missing key(s) {missing}, unknown key(s) {unknown}')


def seed_of(run_dir: Path) -> int:
    """The seed of a ``seed_<n>`` run directory."""
    return int(SEED_DIR.match(Path(run_dir).name).group(1))


def seed_dirs(stage: str | Path, cell: str) -> list[Path]:
    """The ``seed_<n>`` run directories of one cell of a stage, by seed.

    Other folders (``seed_424_OOM_20261126``: a run re-queued after a crash) are skipped.

    Raises:
        FileNotFoundError: the cell has no run.
    """
    cell_dir = Path(stage) / cell
    dirs = [p for p in cell_dir.iterdir() if p.is_dir() and SEED_DIR.match(p.name)]
    if not dirs:
        raise FileNotFoundError(f'no seed_<n> run in {cell_dir}')
    return sorted(dirs, key=seed_of)


def val_table(run_dir: str | Path, epoch_offset: int = 1) -> pd.DataFrame:
    """Every ``val/...`` metric of a run, one row per epoch (index: epoch + ``epoch_offset``).

    The logger may write the metrics of one epoch in several rows; they are merged.

    Raises:
        FileNotFoundError: the run has not exactly one ``*/version_*/metrics.csv``.
    """
    files = sorted(Path(run_dir).glob('*/version_*/metrics.csv'))
    if len(files) != 1:
        raise FileNotFoundError(
            f'{run_dir}: expected one */version_*/metrics.csv, found {len(files)}'
        )
    df = pd.read_csv(files[0])
    cols = [c for c in df.columns if c.startswith('val/')]
    table = df.groupby('epoch')[cols].first().dropna(how='all')
    table.index = table.index.astype(int) + epoch_offset
    return table


def completed(run_dir: str | Path) -> bool:
    """Whether a run finished: ``status: completed`` in its ``run_info.yaml``."""
    info = Path(run_dir) / 'run_info.yaml'
    return info.exists() and OmegaConf.load(info).get('status') == 'completed'


def mean_sem(curves: list[pd.Series]) -> pd.DataFrame:
    """Mean and standard error of the mean over runs, at the epochs every run reached.

    Returns:
        Columns ``mean``, ``sem`` (NaN for a single run) and ``n``, indexed by epoch.
    """
    table = pd.concat(curves, axis=1, join='inner')
    n = table.shape[1]
    return pd.DataFrame(
        {
            'mean': table.mean(axis=1),
            'sem': table.std(axis=1, ddof=1) / np.sqrt(n),
            'n': n,
        }
    )


def reference_best(pattern: str, column: str, n_runs: int) -> np.ndarray:
    """Lowest value of ``column`` in each metrics.csv matching ``pattern`` (one file per run).

    Raises:
        FileNotFoundError: the pattern does not match exactly ``n_runs`` files.
    """
    files = sorted(glob.glob(pattern))
    if len(files) != n_runs:
        raise FileNotFoundError(
            f'{pattern}: expected {n_runs} metrics.csv, found {len(files)}'
        )
    return np.array([pd.read_csv(f)[column].min() for f in files])


def spearman(x, y) -> float:
    """Spearman rank correlation (Pearson correlation of the ranks, ties averaged)."""
    rx = pd.Series(np.asarray(x, dtype=float)).rank().to_numpy()
    ry = pd.Series(np.asarray(y, dtype=float)).rank().to_numpy()
    return float(np.corrcoef(rx, ry)[0, 1])


@dataclass
class Run:
    """One downstream run: its case, dropout setting, seed and per-epoch validation metrics."""

    case: str
    dropout: str
    seed: int
    path: Path
    table: pd.DataFrame
    completed: bool


def load_runs(cfg: dict) -> list[Run]:
    """The runs of every case and dropout setting of ``cfg['cases']`` in ``cfg['stage']``.

    Unfinished runs are kept only when ``cfg['include_unfinished']`` is true; the others are listed on stdout.
    """
    runs, left_out = [], []
    for case, spec in cfg['cases'].items():
        check_keys(spec['cells'], cfg['dropout'], f'cases.{case}.cells')
        for setting, cell in spec['cells'].items():
            for run_dir in seed_dirs(cfg['stage'], cell):
                run = Run(
                    case,
                    setting,
                    seed_of(run_dir),
                    run_dir,
                    val_table(run_dir, cfg['epoch_offset']),
                    completed(run_dir),
                )
                if run.completed or cfg['include_unfinished']:
                    runs.append(run)
                else:
                    left_out.append(run_dir)
    for run_dir in left_out:
        print(f'left out, not finished: {run_dir}')
    return runs


# Top-level groups of ``downstream.texts``: shared ones, then one block per figure (each figure checks its own).
DOWNSTREAM_TEXT_KEYS = {
    'case',
    'pretraining',
    'strategy',
    'dropout',
    'reference',
    'summary',
    'geometry',
    'val_ce',
    'latent',
}


def check_downstream_texts(cfg: dict) -> None:
    """The top-level and shared groups of ``downstream.texts``.

    Raises:
        KeyError: a group or one of its keys is missing or unknown.
    """
    texts = cfg['texts']
    check_keys(texts, DOWNSTREAM_TEXT_KEYS, 'texts')
    check_keys(texts['case'], cfg['cases'], 'texts.case')
    check_keys(texts['pretraining'], cfg['colours'], 'texts.pretraining')
    check_keys(texts['strategy'], cfg['markers'], 'texts.strategy')
    check_keys(texts['dropout'], cfg['dropout'], 'texts.dropout')


def style_of(cfg: dict, case: str) -> dict:
    """Colour (by pretraining), marker and line style (by strategy) of a downstream case."""
    spec = cfg['cases'][case]
    return {
        'colour': cfg['colours'][spec['pretraining']],
        'marker': cfg['markers'][spec['strategy']],
        'ls': cfg['linestyles'][spec['strategy']],
    }


def draw_reference(ax, ref: np.ndarray, cfg: dict) -> None:
    """The GN2 reference as a horizontal level: mean (dashed line) and ± standard deviation (band)."""
    r = cfg['reference']
    mean, std = ref.mean(), ref.std(ddof=1)
    ax.axhspan(
        mean - std, mean + std, color=r['colour'], alpha=r['band_alpha'], lw=0, zorder=0
    )
    ax.axhline(mean, color=r['colour'], ls='--', lw=0.8, zorder=1)


def reference_handle(cfg: dict) -> tuple:
    """Legend handle of :func:`draw_reference` (band and dashed line drawn on top of each other)."""
    r = cfg['reference']
    band = Patch(color=r['colour'], alpha=r['band_alpha'], lw=0)
    return band, Line2D([], [], color=r['colour'], ls='--', lw=0.8)


def best_row(run: Run, ce_column: str) -> pd.Series:
    """The validation metrics of a run at its epoch of lowest ``ce_column`` (``name`` = that epoch)."""
    return run.table.loc[run.table[ce_column].idxmin()]


def apply_style(path: str | Path) -> None:
    """Set matplotlib's rcParams from the ``rc:`` block of a YAML file."""
    plt.rcParams.update(load_config(path, 'rc'))


def save(fig, out_dir: str | Path, name: str, formats: list[str]) -> list[Path]:
    """Write a figure once per format (at its own size: no tight bounding box) and close it."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f'{name}.{ext}' for ext in formats]
    for path in paths:
        fig.savefig(path)
    plt.close(fig)
    for path in paths:
        print(f'wrote {path}')
    return paths
