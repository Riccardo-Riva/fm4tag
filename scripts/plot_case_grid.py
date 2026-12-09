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
  epoch_mean        (optional) a second version of every epoch figure, ``<training>_<name>_mean.png``: per case the
                    mean over its runs and a ± standard-error band (``case_grid_epochs.plot_epochs_mean``)

plus ``runs.csv`` (one row per run) and ``cases.csv`` (n, mean, std, min, max of the lowest validation CE per case).

A summary figure with a ``column`` plots that column of ``test_metrics.per_run`` (``arm_test_metrics.py``'s
per_run.csv, matched to the runs by run directory; every listed run must have a row) instead of the lowest
validation CE, e.g. a test rejection; its reference level is then the mean ± sample std of that column over the rows
of ``test_metrics.reference_arm`` (one per reference model).  With ``mark_infeasible`` the runs whose fractions did
not reach the floors on validation get their own marker.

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

import numpy as np
import pandas as pd
import yaml
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).parent))
import case_grid_epochs as cge  # noqa: E402 -- the epoch figures
import case_grid_summary as cgs  # noqa: E402 -- the summary figures
import plot_arm_epochs as pae  # noqa: E402 -- run config, arm metadata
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


def reference_level(rc: dict) -> tuple[float, float, int]:
    """Mean, sample std and number of runs of the reference's lowest ``rc['column']`` value."""
    files = sorted(glob.glob(rc['metrics_glob']))
    if not files:
        raise FileNotFoundError(f'reference: no file matches {rc["metrics_glob"]}')
    best = np.array([pd.read_csv(f)[rc['column']].dropna().min() for f in files])
    return float(best.mean()), float(best.std(ddof=1)), len(best)


def add_test_metrics(
    runs: pd.DataFrame, per_run: pd.DataFrame, columns: list[str]
) -> pd.DataFrame:
    """``runs`` plus ``columns`` and ``feasible`` of arm_test_metrics' per-run table, matched by run directory.

    Raises:
        ValueError: a run without a row in ``per_run``.
    """
    scored = per_run.dropna(subset=['run_dir']).set_index('run_dir')
    missing = sorted(set(runs['run_dir']) - set(scored.index))
    if missing:
        raise ValueError(
            f'{len(missing)} runs have no row in the test metrics, e.g. {missing[0]}'
        )
    return runs.join(scored[[*columns, 'feasible']], on='run_dir')


def column_level(
    per_run: pd.DataFrame, arm: str, column: str
) -> tuple[float, float, int]:
    """Mean, sample std and number of models of the reference's ``column`` (its rows in the per-run table)."""
    values = per_run.loc[per_run['arm'] == arm, column]
    if values.empty:
        raise ValueError(f'the test metrics have no {arm} row')
    return float(values.mean()), float(values.std(ddof=1)), len(values)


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
    columns = sorted(
        {fc['column'] for fc in gc['summary_figures'].values() if 'column' in fc}
    )
    per_run = pd.read_csv(gc['test_metrics']['per_run']) if columns else None
    if columns:
        runs = add_test_metrics(runs, per_run, columns)
    runs.to_csv(out_dir / 'runs.csv', index=False)
    table = case_table(runs)
    table.to_csv(out_dir / 'cases.csv', index=False, float_format='%.4f')
    print(table.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    ref = reference_level(gc['reference']) if gc.get('reference') else None
    if ref:
        print(f'reference: {ref[0]:.4f} ± {ref[1]:.4f} over {ref[2]} runs')

    for name, fc in gc['summary_figures'].items():
        level = ref
        if 'column' in fc:
            arm = gc['test_metrics']['reference_arm']
            level = column_level(per_run, arm, fc['column'])
            print(
                f'{name}: {arm} {level[0]:.4g} ± {level[1]:.2g} over {level[2]} models'
            )
        cgs.plot_summary(runs, gc, name, level, out_dir / fc['filename'])
    for training in gc['trainings']:
        for name in gc['epoch_figures']:
            cge.plot_epochs(
                runs, gc, training, name, ref, out_dir / f'{training}_{name}.png'
            )
            if gc.get('epoch_mean'):
                cge.plot_epochs_mean(
                    runs,
                    gc,
                    training,
                    name,
                    ref,
                    out_dir / f'{training}_{name}_mean.png',
                )


if __name__ == '__main__':
    main()
