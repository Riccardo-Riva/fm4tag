"""Plots of scripts/smearing_robustness.py: b-efficiency and rejections at fixed cuts against the smearing sigma.

One figure per block of cases (e.g. without / with dropout), working point, group of panels and smearing, as
``<out_dir>/<block>/wp<NN>/<group>/<smearing>.png``; each panel one (metric, kind) pair of the group, kind
``absolute`` (the value) or ``relative`` (each run's value over its own value at sigma 0).  Each case is the mean over its runs with a band of ± the sample std.  Also writes summary.csv (mean, std,
n per case, smearing, working point and sigma).  Every text drawn comes from the config's ``texts``.

  python scripts/plot_smearing_robustness.py --config experiments/2026-12_smearing-robustness/configs/plots_smearing_D_small_C.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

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


def plot_smearing(
    summary: pd.DataFrame,
    smearing: str,
    block: str,
    wp: float,
    columns: list,
    pc: dict,
    out_path: Path,
) -> None:
    """One figure at one working point: one panel per (metric, kind) of ``columns``, one line per case of ``block``."""
    texts = pc['texts']
    fig, axes = plt.subplots(
        1, len(columns), figsize=tuple(pc['figsize']), squeeze=False
    )
    sel = summary[(summary.smearing == smearing) & np.isclose(summary.wp, wp)]
    handles = {}
    for case, arm in pc['blocks'][block].items():
        r = sel[sel.arm == arm].sort_values('sigma')
        if r.empty:
            print(f'  {block}/{smearing}: no runs of {arm}')
            continue
        colour = pc['cases'][case]['colour']
        n = int(r[f'{METRICS[0]}_absolute_count'].max())
        label = texts['case'][case] + (
            texts['n_runs'].format(n=n) if pc.get('show_n') else ''
        )
        for ax, (metric, kind) in zip(axes[0], columns):
            col = f'{metric}_{kind}'
            mean, std = (
                r[f'{col}_mean'].to_numpy(),
                r[f'{col}_std'].fillna(0).to_numpy(),
            )
            (line,) = ax.plot(r.sigma, mean, color=colour, marker='o', **pc['line'])
            ax.fill_between(
                r.sigma,
                mean - std,
                mean + std,
                color=colour,
                alpha=pc['band_alpha'],
                linewidth=0,
            )
            handles[case] = (line, label)
    for ax, (metric, kind) in zip(axes[0], columns):
        if kind == 'relative':
            ax.axhline(1.0, **pc['reference_line'])
        elif metric == 'b_eff':
            ax.axhline(wp, **pc['reference_line'])
        ax.set_xscale(pc['xscale']['name'], **pc['xscale'].get('kwargs', {}))
        if pc.get('xlim'):
            ax.set_xlim(*pc['xlim'])
        ax.grid(alpha=0.3)
        ax.set_title(texts['column'][f'{metric}_{kind}'])
        ax.set_xlabel(texts['xlabel'].get(smearing, texts['xlabel']['default']))
    fig.suptitle(
        texts['title'].format(
            smearing=texts['smearing'].get(smearing, smearing), wp=100 * wp
        )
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
        for wp in (float(w) for w in pc['working_points']):
            for group, columns in pc['groups'].items():
                for smearing in smearings:
                    path = (
                        out_dir
                        / block
                        / f'wp{100 * wp:.0f}'
                        / group
                        / f'{smearing}.png'
                    )
                    plot_smearing(summary, smearing, block, wp, columns, pc, path)
                    n += 1
    print(f'saved {n} figures and summary.csv under {out_dir}')


if __name__ == '__main__':
    main()
