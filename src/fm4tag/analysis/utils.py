import numpy as np
import pandas as pd
import yaml

def load_run_info(loaded_info, run_dir):
    """Load run_info.yaml from a run_dir and return a dict with the info."""
    info_file = run_dir / 'run_info.yaml'
    if not info_file.exists():
        return {}
    info = yaml.safe_load(info_file.read_text())
    info['metrics_csv'] = sorted(run_dir.glob(f'{run_dir.parent.name}/version_*/metrics.csv'))[-1]
    return info


def load_runs(stages, base_dir):
    """One row per run (index '<cell>_s<seed>'): model, pretraining, seed, status and where its files are."""
    rows = []
    for stage in stages:
        for run_dir in sorted((base_dir / stage).glob('p*_*/seed_*')):
            seed = run_dir.name.removeprefix('seed_')
            if not seed.isdigit():  # e.g. seed_424_OOM_20261126: a failed attempt, re-run as seed_424
                continue
            cell = run_dir.parent.name  # e.g. p1_small_RC
            pretraining, model = cell.split('_', 1)
            info = load_run_info(run_dir)
            rows.append({
                'run': f'{cell}_s{seed}',
                'model': model,
                'pretraining': pretraining.upper(),
                'seed': int(seed),
                'cell': cell,
                'status': info.get('status'),
                'node': info.get('node'),
                'hours': info.get('elapsed_seconds', np.nan) / 3600,
                'metrics_csv': sorted(run_dir.glob(f'{cell}/version_*/metrics.csv'))[-1],
                'run_dir': run_dir,
            })
    return pd.DataFrame(rows).set_index('run')