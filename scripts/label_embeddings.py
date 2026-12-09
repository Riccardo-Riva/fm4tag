"""Embedding quality per jet flavour: effective rank and uniformity of each run's track, jet-feature and global jet
embeddings, taken from its best checkpoint (lowest validation CE) on the jets of one flavour at a time.

Two steps, so that the GPU part can be split over cards:

  python scripts/label_embeddings.py --config experiments/2026-11_four-way-jc-dropout/configs/label_embeddings.yaml --extract --part 0/2
  python scripts/label_embeddings.py --config experiments/2026-11_four-way-jc-dropout/configs/label_embeddings.yaml --metrics

``--extract`` (GPU), per run ``<training>_<cell>_s<seed>``: the embeddings per flavour group of the ``split`` file
(``<out_dir>/<run>.npz``, key ``<embedding>/<group>``, ``(n, d)`` float16) and ``<run>.yaml`` (checkpoint, best
epoch, git commit, the metrics computed on the float32 embeddings, the val check).  A run whose yaml exists is
skipped (``--recompute`` redoes it).  ``--metrics`` (CPU, light) reads the yamls only and writes ``runs.csv`` (best
val CE, pretraining, outlier flag per training and case), ``metrics.csv`` and ``val_check.csv``.

Val check: group ``all`` of the first ``n_samples`` val jets (tracks), with the training callback's definitions, is
what EmbeddingMetrics logged at the best epoch (val loader not shuffled).  How the groups are built: embedding_groups.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch
import yaml
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).parent))
import embedding_groups as eg  # noqa: E402 -- per-flavour groups, metrics, storage
import plot_case_grid as pcg  # noqa: E402 -- a run's config checked against its listing
import roc_comparison as rc  # noqa: E402 -- run config, best checkpoint, model rebuild

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
from fm4tag.datasets.datasets import DatasetCatCon  # noqa: E402
from fm4tag.datasets.loader import make_batch_dataloader  # noqa: E402

MAD_TO_STD = 1.4826  # 1.4826 x MAD estimates the standard deviation of normal data


# ---------------------------------------------------------------------------
# Runs and outliers
# ---------------------------------------------------------------------------


def find_runs(trainings: dict, cases: dict) -> pd.DataFrame:
    """One row per run (index ``<training>_<cell>_s<seed>``) of every training's stages x cells.

    Raises:
        ValueError: a run whose config disagrees with its training and case, or two runs with the same key.
    """
    rows = []
    for training, tc in trainings.items():
        for case, cells in tc['cells'].items():
            for stage in tc['stages']:
                for cell in cells:
                    for run_dir in sorted((Path(stage) / cell).glob('seed_*')):
                        seed = run_dir.name.removeprefix('seed_')
                        if not seed.isdigit():  # e.g. seed_424_OOM_<date>: a failed attempt, re-run as seed_<s>
                            continue
                        meta = pcg.check_run(run_dir, pcg.expected(tc, cases[case]))
                        rows.append({'run': f'{training}_{cell}_s{seed}', 'training': training, 'case': case,
                                     'cell': cell, 'seed': int(seed), 'pretraining': meta['pretraining'] or '',
                                     'run_dir': run_dir})  # fmt: skip
    if not rows:
        raise FileNotFoundError(
            f'no seed_* run folders under the trainings {sorted(trainings)}'
        )
    runs = pd.DataFrame(rows)
    duplicated = runs.run[runs.run.duplicated()].tolist()
    if duplicated:
        raise ValueError(f'runs listed twice: {duplicated}')
    return runs.set_index('run')


def run_status(run_dir: Path) -> str:
    """The ``status`` of the run's ``run_info.yaml`` (``completed`` when its training ended), else ``unknown``."""
    info = run_dir / 'run_info.yaml'
    return (
        (yaml.safe_load(info.read_text()) or {}).get('status', 'unknown')
        if info.exists()
        else 'unknown'
    )


def best_epoch(metrics_csv: Path, monitor: str) -> tuple[int, float]:
    """Epoch (0-based, as in the checkpoint names) and value of the lowest ``monitor``."""
    per_epoch = (
        pd.read_csv(metrics_csv)
        .dropna(subset=[monitor])
        .groupby('epoch')[monitor]
        .last()
    )
    epoch = int(per_epoch.idxmin())
    return epoch, float(per_epoch[epoch])


def mad_outliers(values: pd.Series, k: float) -> pd.Series:
    """True where a value lies above ``median + k * 1.4826 * MAD`` (a high validation CE marks a bad run).

    The MAD ignores the outliers themselves, unlike the std.  A MAD of zero flags nothing: no spread to judge by.
    """
    median = values.median()
    scale = MAD_TO_STD * (values - median).abs().median()
    if scale == 0:
        return pd.Series(False, index=values.index)
    return values > median + k * scale


def run_table(runs: pd.DataFrame, metas: dict, k: float) -> pd.DataFrame:
    """``runs`` with each run's best epoch and val CE, and the outlier flag within its training and case."""
    table = runs.drop(columns='run_dir').assign(
        best_epoch=[metas[r]['best_epoch'] for r in runs.index],
        best_val_ce=[metas[r]['best_val_ce'] for r in runs.index],
    )
    table['outlier'] = (
        table.groupby(['training', 'case'])['best_val_ce']
        .transform(lambda v: mad_outliers(v, k))
        .astype(bool)
    )
    return table


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------


def make_loader(run_cfg, split: str, batch_size: int, num_workers: int):
    """The run's own ``<split>_dataset_path``, unshuffled, normalised with the run's (train) statistics."""
    chunk = run_cfg.get('chunk_size')
    if chunk and batch_size % chunk:
        raise ValueError(
            f'batch_size {batch_size} is not a multiple of the chunk_size {chunk}'
        )
    dataset = DatasetCatCon(
        file_path=str(run_cfg[f'{split}_dataset_path']),
        variables=OmegaConf.to_container(run_cfg.variables, resolve=True),
        global_object=run_cfg.global_object,
        constituent_objects=list(run_cfg.constituent_objects),
        norm_dict=rc._load_yaml(run_cfg.get('norm_dict_path')),
        class_dict=rc._load_yaml(run_cfg.get('class_dict_path')),
    )
    return make_batch_dataloader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )


def val_check(
    module, run_cfg, lc, names, device, metrics_csv: Path, epoch: int
) -> dict:
    """The callback's metrics recomputed on the first ``n_samples`` val jets, next to the logged ones."""
    n = int(OmegaConf.select(run_cfg, 'callbacks.embedding_metrics.n_samples'))
    loader = make_loader(run_cfg, 'val', lc['batch_size'], lc['num_workers'])
    consts = list(run_cfg.constituent_objects)
    first = eg.collect(
        module, loader, names, consts, {'all': None}, n, device, lc['precision']
    )
    logged = pd.read_csv(metrics_csv).query('epoch == @epoch')
    check = {'n': n}
    for name in names:
        check[name] = {}
        for metric, value in eg.callback_metrics(
            first[name]['all'], lc['uniformity_seed']
        ).items():
            column = logged.get(f'val/{name}/{metric}', pd.Series(dtype=float)).dropna()
            check[name][metric] = {
                'logged': float(column.iloc[-1]) if len(column) else None,
                'recomputed': value,
            }
    return check


def extract(lc: dict, runs: pd.DataFrame, part: str, recompute: bool) -> None:
    index, count = (int(x) for x in part.split('/'))
    out_dir = Path(lc['out_dir'])
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    commit = subprocess.run(
        ['git', 'describe', '--always', '--dirty'], capture_output=True, text=True
    ).stdout.strip()
    names = list(lc['embeddings'])
    for run, r in runs.iloc[index::count].iterrows():
        npz_path = out_dir / f'{run}.npz'
        if npz_path.with_suffix('.yaml').exists() and not recompute:
            print(f'{run}: done, skipped')
            continue
        status = run_status(r.run_dir)
        if (
            status != 'completed'
        ):  # its best checkpoint may still change: never read it provisionally
            print(
                f'{run}: training {status}, skipped (the --metrics step will miss it)'
            )
            continue
        print(f'{run}: {r.run_dir}')
        run_cfg = rc.find_run_config(r.run_dir)
        ckpt = rc.resolve_checkpoint(r.run_dir, run_cfg, 'best')
        metrics_csv = ckpt.parent.parent / 'metrics.csv'
        epoch, val_ce = best_epoch(metrics_csv, lc['monitor'])
        if f'epoch{epoch:03d}' not in ckpt.name:
            raise FileNotFoundError(
                f'{run}: no checkpoint of the best epoch {epoch} ({ckpt.name} found)'
            )
        # The training runner's numerical setup: the tail of a low-rank embedding's spectrum sits at the
        # rounding level, so its effective rank moves with it.
        torch.set_float32_matmul_precision(
            run_cfg.get('float32_matmul_precision', 'high')
        )
        module = rc.build_module(run_cfg, ckpt).to(device)

        check = val_check(module, run_cfg, lc, names, device, metrics_csv, epoch)
        loader = make_loader(run_cfg, lc['split'], lc['batch_size'], lc['num_workers'])
        consts = list(run_cfg.constituent_objects)
        emb = eg.collect(
            module,
            loader,
            names,
            consts,
            lc['groups'],
            lc['n_per_group'],
            device,
            lc['precision'],
        )
        values = {
            name: {g: eg.group_metrics(z, device) for g, z in by_group.items()}
            for name, by_group in emb.items()
        }
        meta = {
            'run': run, 'training': r.training, 'case': r.case, 'cell': r.cell, 'seed': int(r.seed),
            'pretraining': r.pretraining, 'run_dir': str(r.run_dir), 'checkpoint': str(ckpt), 'best_epoch': epoch,
            'best_val_ce': val_ce, 'split': lc['split'], 'data_file': str(run_cfg[f"{lc['split']}_dataset_path"]),
            'n_per_group': lc['n_per_group'], 'batch_size': lc['batch_size'], 'precision': lc['precision'],
            'device': str(device), 'float32_matmul_precision': run_cfg.get('float32_matmul_precision', 'high'),
            'git_commit': commit, 'metrics': values, 'val_check': check,
        }  # fmt: skip
        eg.save_run(npz_path, emb, meta)
        print(f'{run}: saved {npz_path.name}')
        del module, emb
        if device.type == 'cuda':
            torch.cuda.empty_cache()


def tables(lc: dict, runs: pd.DataFrame) -> None:
    out_dir = Path(lc['out_dir'])
    metas = {
        run: yaml.safe_load((out_dir / f'{run}.yaml').read_text()) for run in runs.index
    }
    k = lc['outliers']['k_mad']
    table = run_table(runs, metas, k)
    table.to_csv(out_dir / 'runs.csv')

    rows, checks = [], []
    for run, r in table.iterrows():
        head = {
            'run': run,
            'training': r.training,
            'case': r.case,
            'seed': r.seed,
            'outlier': r.outlier,
        }
        for name, by_group in metas[run]['metrics'].items():
            for group, by_metric in by_group.items():
                for metric, value in by_metric.items():
                    rows.append({**head, 'embedding': name, 'group': group, 'n': metas[run]['n_per_group'],
                                 'metric': metric, 'value': value})  # fmt: skip
        for name, by_metric in metas[run]['val_check'].items():
            if name == 'n':
                continue
            for metric, v in by_metric.items():
                rel = v['recomputed'] / v['logged'] - 1 if v['logged'] else float('nan')
                checks.append(
                    {
                        'run': run,
                        'embedding': name,
                        'metric': metric,
                        **v,
                        'rel_diff': rel,
                    }
                )
    pd.DataFrame(rows).to_csv(out_dir / 'metrics.csv', index=False)
    checks = pd.DataFrame(checks)
    checks.to_csv(out_dir / 'val_check.csv', index=False)

    print(table.drop(columns=['cell']).to_string())
    print(f'outliers (median + {k} x 1.4826 x MAD of the best val CE, per training and case): '
          f'{list(table.index[table.outlier])}')  # fmt: skip
    print('val check, |recomputed / logged - 1|, max per embedding and metric:')
    print(
        checks.assign(abs_rel=checks.rel_diff.abs())
        .groupby(['embedding', 'metric'])
        .abs_rel.max()
        .to_string()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--config', required=True)
    step = parser.add_mutually_exclusive_group(required=True)
    step.add_argument(
        '--extract',
        action='store_true',
        help='GPU: embeddings and metrics of every run of --part',
    )
    step.add_argument(
        '--metrics',
        action='store_true',
        help='CPU: runs.csv, metrics.csv, val_check.csv',
    )
    parser.add_argument(
        '--part',
        default='0/1',
        help='i/k: this process takes runs i, i+k, ... (default 0/1)',
    )
    parser.add_argument(
        '--recompute', action='store_true', help='redo runs already extracted'
    )
    args = parser.parse_args()

    lc = yaml.safe_load(Path(args.config).read_text())['label_embeddings']
    runs = find_runs(lc['trainings'], lc['cases'])
    if args.extract:
        extract(lc, runs, args.part, args.recompute)
    else:
        tables(lc, runs)


if __name__ == '__main__':
    main()
