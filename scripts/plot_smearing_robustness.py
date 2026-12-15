"""Plots of scripts/smearing_robustness.py: b-efficiency and rejections at fixed cuts against the smearing sigma.

One figure per block of cases (e.g. without / with dropout), group of panels and smearing, as
``<out_dir>/<block>/<group>/<smearing>.png``: rows = working points, columns = the group's (metric, kind) pairs, kind
``absolute`` (the value) or ``relative`` (each run's value over its own value at sigma 0, drawn as ratio - 1 on
``ratio_scale``).  Each case is the mean over its runs with a band of ± the sample std.  Also writes summary.csv (mean, std,
n per case, smearing, working point and sigma).  Every text drawn comes from the config's ``texts``.

  python scripts/plot_smearing_robustness.py --config experiments/2026-12_smearing-robustness/configs/plots_smearing_D_small_C.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

METRICS = ('b_eff', 'u_rej', 'c_rej', 'tau_rej')
KEYS = ['arm', 'smearing', 'wp', 'sigma']


def read_per_run(per_run_dir: Path, sigma_max: float | None = None) -> pd.DataFrame:
    """All per-run CSVs of one config; rejections that are inf (no background jet passes the cut) become NaN.

    Args:
        per_run_dir: folder of the per-run CSVs.
        sigma_max: if given, only the rows with sigma <= sigma_max.

    Raises:
        FileNotFoundError: no CSV in ``per_run_dir``.
    """
    files = sorted(per_run_dir.glob('*.csv'))
    if not files:
        raise FileNotFoundError(f'no per-run CSV in {per_run_dir}')
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if sigma_max is not None:
        df = df[df.sigma <= sigma_max].reset_index(drop=True)
    values = df[list(METRICS)]
    n_inf = int(np.isinf(values).to_numpy().sum())
    if n_inf:
        print(f'{n_inf} infinite values set to NaN (no jet above the cut)')
    df[list(METRICS)] = values.replace([np.inf, -np.inf], np.nan)
    return df


def add_relative(df: pd.DataFrame) -> pd.DataFrame:
    """``<metric>_relative`` = the run's value over its own value at sigma 0 (same smearing and working point)."""
    nominal = df[df.sigma == 0.0].set_index(['run_dir', 'smearing', 'wp'])[
        list(METRICS)
    ]
    if nominal.index.has_duplicates:
        raise ValueError(
            'more than one sigma-0 row for a run, smearing and working point'
        )
    base = nominal.reindex(pd.MultiIndex.from_frame(df[['run_dir', 'smearing', 'wp']]))
    out = df.copy()
    for m in METRICS:
        out[f'{m}_absolute'] = df[m]
        out[f'{m}_relative'] = df[m].to_numpy() / base[m].to_numpy()
    return out


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Mean, sample std and number of runs per (arm, smearing, wp, sigma) of every ``<metric>_<kind>`` column."""
    cols = [f'{m}_{k}' for m in METRICS for k in ('absolute', 'relative')]
    out = df.groupby(KEYS, sort=False)[cols].agg(['mean', 'std', 'count'])
    out.columns = [f'{c}_{s}' for c, s in out.columns]
    return out.reset_index()


def ratio_tick(fmt: str):
    """Tick formatter of an axis that shows ratio - 1: labels the ratio itself, ``fmt`` with ``{value}``."""
    return matplotlib.ticker.FuncFormatter(lambda t, _pos: fmt.format(value=1.0 + t))


def fit_ratio_axis(
    ax,
    lo: float,
    hi: float,
    ticks: list[float] | None,
    min_distance: float = 0.0,
    margin: float = 0.05,
) -> None:
    """y range of a ratio - 1 axis: the data range [lo, hi], reaching at least ``min_distance`` from 0 on each side
    that has data (both sides if the data are all 0), padded by ``margin`` of its height on the axis' own (e.g.
    symlog) scale; no side of 1 without data takes space. Ticks at the ratios ``ticks`` (None: the axis' own).

    ``min_distance`` keeps changes far below it from filling the panel, and puts at least one labelled tick
    (1 ± min_distance, when listed in ``ticks``) next to 1.
    """
    if lo >= 0.0 and hi <= 0.0:  # flat: no side has data
        lo, hi = -min_distance, min_distance
    if lo < 0.0:
        lo = min(lo, -min_distance)
    if hi > 0.0:
        hi = max(hi, min_distance)
    transform = ax.yaxis.get_transform()
    t_lo, t_hi = transform.transform([lo, hi])
    pad = margin * max(t_hi - t_lo, 1e-9)
    limits = transform.inverted().transform([t_lo - pad, t_hi + pad])
    if ticks is not None:
        ax.set_yticks([t - 1.0 for t in ticks])
    ax.set_ylim(*limits)


def plot_smearing(
    summary: pd.DataFrame,
    smearing: str,
    block: str,
    columns: list,
    pc: dict,
    out_path: Path,
) -> None:
    """One figure: rows = working points, one panel per (metric, kind) of ``columns``, one line per case of ``block``.

    A ``relative`` panel draws ratio - 1 on ``pc['ratio_scale']`` (e.g. symlog: logarithmic in the distance from 1,
    either side), its ticks labelled with the ratio. ``pc['x_axis']`` is ``value`` (sigma on ``pc['xscale']``) or
    ``index`` (the sigmas equally spaced, each tick labelled with its value by ``texts['sigma_tick']``).

    Raises:
        ValueError: if ``pc['x_axis']`` is neither ``value`` nor ``index``.
    """
    texts, wps = pc['texts'], [float(w) for w in pc['working_points']]
    fig, axes = plt.subplots(
        len(wps), len(columns), figsize=tuple(pc['figsize']), squeeze=False, sharex=True
    )
    if pc['x_axis'] not in ('value', 'index'):
        raise ValueError(f"x_axis must be 'value' or 'index', got {pc['x_axis']!r}")
    sel = summary[summary.smearing == smearing]
    sigmas = np.sort(sel.sigma.unique())  # positions shared by every case

    def x_of(sigma: pd.Series) -> np.ndarray:
        if pc['x_axis'] == 'index':
            return np.searchsorted(sigmas, sigma.to_numpy())
        return sigma.to_numpy()

    handles = {}
    ranges = np.full((len(wps), len(columns), 2), [np.inf, -np.inf])
    for case, arm in pc['blocks'][block].items():
        rows = sel[sel.arm == arm]
        if rows.empty:
            print(f'  {block}/{smearing}: no runs of {arm}')
            continue
        colour = pc['cases'][case]['colour']
        n = int(rows[f'{METRICS[0]}_absolute_count'].max())
        label = texts['case'][case] + (
            texts['n_runs'].format(n=n) if pc.get('show_n') else ''
        )
        for i, wp in enumerate(wps):
            r = rows[np.isclose(rows.wp, wp)].sort_values('sigma')
            for j, (metric, kind) in enumerate(columns):
                col = f'{metric}_{kind}'
                mean = r[f'{col}_mean'].to_numpy() - (
                    1.0 if kind == 'relative' else 0.0
                )
                std = r[f'{col}_std'].fillna(0).to_numpy()
                ax = axes[i, j]
                x = x_of(r.sigma)
                (line,) = ax.plot(x, mean, color=colour, marker='o', **pc['line'])
                ax.fill_between(
                    x,
                    mean - std,
                    mean + std,
                    color=colour,
                    alpha=pc['band_alpha'],
                    linewidth=0,
                )
                handles[case] = (line, label)
                if len(mean):
                    ranges[i, j] = [
                        min(ranges[i, j, 0], np.nanmin(mean - std)),
                        max(ranges[i, j, 1], np.nanmax(mean + std)),
                    ]
    for i, wp in enumerate(wps):
        for j, (metric, kind) in enumerate(columns):
            ax = axes[i, j]
            if kind == 'relative':
                ax.axhline(0.0, **pc['reference_line'])
                ax.set_yscale(
                    pc['ratio_scale']['name'], **pc['ratio_scale'].get('kwargs', {})
                )
                ax.yaxis.set_major_formatter(ratio_tick(texts['ratio_tick']))
                if np.isfinite(ranges[i, j]).all():
                    fit_ratio_axis(
                        ax, *ranges[i, j], pc['ratio_ticks'], pc['ratio_min_distance']
                    )
            elif metric == 'b_eff':
                ax.axhline(wp, **pc['reference_line'])
            if pc['x_axis'] == 'index':
                ax.set_xticks(
                    range(len(sigmas)),
                    [texts['sigma_tick'].format(value=s) for s in sigmas],
                )
            else:
                ax.set_xscale(pc['xscale']['name'], **pc['xscale'].get('kwargs', {}))
                if pc.get('xlim'):
                    ax.set_xlim(*pc['xlim'])
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(texts['column'][f'{metric}_{kind}'])
            if j == 0:
                ax.set_ylabel(texts['row'].format(wp=100 * wp))
            if i == len(wps) - 1:
                ax.set_xlabel(texts['xlabel'].get(smearing, texts['xlabel']['default']))
    fig.suptitle(
        texts['title'].format(smearing=texts['smearing'].get(smearing, smearing))
    )
    fig.legend(
        [h for h, _ in handles.values()],
        [lab for _, lab in handles.values()],
        title=texts['block'][block],
        loc='center left',
        bbox_to_anchor=(1.0, 0.5),
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=pc['dpi'], bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--config', type=Path, required=True, help='YAML config')
    args = parser.parse_args()
    pc = OmegaConf.to_container(
        OmegaConf.load(args.config)['smearing_plots'], resolve=True
    )

    df = add_relative(read_per_run(Path(pc['per_run_dir']), pc.get('sigma_max')))
    print(
        f'{df.run_dir.nunique()} runs: '
        + ', '.join(
            f'{a} {n}'
            for a, n in df.groupby('arm', sort=False).run_dir.nunique().items()
        )
    )
    summary = summarise(df)
    out_dir = Path(pc['out_dir'])
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / 'summary.csv', index=False)
    smearings = pc.get('smearings') or list(dict.fromkeys(df.smearing))
    n = 0
    for block in pc['blocks']:
        for group, columns in pc['groups'].items():
            for smearing in smearings:
                path = out_dir / block / group / f'{smearing}.png'
                plot_smearing(summary, smearing, block, columns, pc, path)
                n += 1
    print(f'saved {n} figures and summary.csv under {out_dir}')


if __name__ == '__main__':
    main()
