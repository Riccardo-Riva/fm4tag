"""Response of trained taggers to smeared inputs: b-efficiency and light / c / tau rejection at FIXED cuts.

Each working point's cut on the b-tagging discriminant is set on the nominal test sample (the simulation the tagger
was calibrated on); the same cut is then applied to the test sample with one input feature smeared
(``fm4tag.analysis.perturbations``), which stands for data the cut could not be tuned on.  Every model sees the
same smeared jets: the noise depends on the config's seed, the batch and the smearing only, and the same noise is
scaled to every sigma.  The jet selection (``cuts``) is made on the unsmeared values.

  python scripts/smearing_robustness.py --config experiments/2026-12_smearing-robustness/configs/smearing_D_small_C.yaml --part 0/2

One CSV per run under ``<out_dir>/per_run/`` (rows: smearing x sigma x working point, sigma 0 = nominal), with a
YAML next to it naming the checkpoint, the git commit and the seed; a run whose CSV exists is skipped.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from ftag.utils import calculate_efficiency, calculate_rejection
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).parent))
import arm_test_metrics as atm  # noqa: E402 -- cuts and truth of the test file
import plot_arm_epochs as pae  # noqa: E402 -- run selection from .hydra configs
import roc_comparison as rc  # noqa: E402 -- model rebuild, checkpoint lookup

from fm4tag.analysis.perturbations import Smearing, resolve_smearings, smear_batch  # noqa: E402
from fm4tag.datasets.datasets import DatasetCatCon  # noqa: E402
from fm4tag.datasets.loader import make_batch_dataloader  # noqa: E402

NOMINAL = 'nominal'


def b_discriminant(probs: torch.Tensor, fractions: dict[str, float]) -> torch.Tensor:
    """log(p_b / (f_c p_c + f_tau p_tau + (1 - f_c - f_tau) p_u)); columns in ``rc.FLAVOURS`` order."""
    p = {f: probs[:, i].double() for i, f in enumerate(rc.FLAVOURS)}
    f_u = 1.0 - fractions['c'] - fractions['tau']
    return torch.log(
        p['b'] / (fractions['c'] * p['c'] + fractions['tau'] * p['tau'] + f_u * p['u'])
    )


def noise_seed(base: int, batch_idx: int, smearing_idx: int) -> int:
    """Seed of one batch's noise for one smearing: independent of the model and of sigma."""
    return int(
        np.random.SeedSequence([base, batch_idx, smearing_idx]).generate_state(1)[0]
    )


def smeared_discriminants(
    module: torch.nn.Module,
    batches,
    smearings: list[Smearing],
    sigmas: list[float],
    norm: dict,
    global_object: str,
    fractions: dict[str, float],
    device: torch.device,
    base_seed: int,
    precision: str = 'fp32',
) -> dict[tuple[str, float], np.ndarray]:
    """The b discriminant of every jet, nominal and for every (smearing, sigma), in one pass over ``batches``.

    Returns:
        ``(NOMINAL, 0.0)`` and ``(smearing.name, sigma)`` -> float64 array over all jets, in file order.
    """
    keys = [(NOMINAL, 0.0)] + [
        (s.name, float(sig)) for s in smearings for sig in sigmas
    ]
    out: dict[tuple[str, float], list[np.ndarray]] = {k: [] for k in keys}
    autocast = torch.autocast(
        device.type,
        dtype=torch.bfloat16,
        enabled=(precision == 'bf16' and device.type == 'cuda'),
    )
    module.to(device).eval()
    with torch.inference_mode(), autocast:
        for b_idx, batch in enumerate(batches):
            batch = {
                'global': batch['global'].to(device, non_blocking=True),
                'constituents': {
                    o: {k: v.to(device, non_blocking=True) for k, v in fields.items()}
                    for o, fields in batch['constituents'].items()
                },
            }

            def disc(b: dict) -> np.ndarray:
                return (
                    b_discriminant(module.predict_step(b, 0).float(), fractions)
                    .cpu()
                    .numpy()
                )

            out[(NOMINAL, 0.0)].append(disc(batch))
            for s_idx, smearing in enumerate(smearings):
                for sigma in sigmas:
                    gen = torch.Generator().manual_seed(
                        noise_seed(base_seed, b_idx, s_idx)
                    )
                    smeared = smear_batch(
                        batch, smearing, float(sigma), norm, global_object, gen
                    )
                    out[(smearing.name, float(sigma))].append(disc(smeared))
    return {k: np.concatenate(v) for k, v in out.items()}


def fixed_cut_metrics(
    discs: dict[tuple[str, float], np.ndarray],
    masks: dict[str, np.ndarray],
    wps: list[float],
) -> pd.DataFrame:
    """b-efficiency and background rejections of every variant at the cuts set on the nominal discriminant.

    Args:
        discs: from :func:`smeared_discriminants`, restricted to the selected jets.
        masks: flavour -> boolean mask over the same jets.
        wps: b-efficiencies that set the cuts on the nominal discriminant.

    Returns:
        One row per (smearing, sigma, wp); each smearing also gets the nominal values as its sigma 0 row.
    """
    nominal = discs[(NOMINAL, 0.0)]
    _, cuts = calculate_rejection(
        nominal[masks['b']], nominal[masks['u']], target_eff=list(wps), return_cuts=True
    )
    names = list(dict.fromkeys(name for name, _ in discs if name != NOMINAL))
    rows = []
    for name in names:
        variants = [(0.0, nominal)] + [
            (sg, d) for (n, sg), d in discs.items() if n == name
        ]
        for sigma, d in variants:
            sig = d[masks['b']]
            cols = {'b_eff': calculate_efficiency(sig, sig, cut_value=list(cuts))}
            for bkg in atm.BACKGROUNDS:
                cols[f'{bkg}_rej'] = calculate_rejection(
                    sig, d[masks[bkg]], cut_value=list(cuts)
                )
            for i, (wp, cut) in enumerate(zip(wps, cuts)):
                row = {'smearing': name, 'sigma': sigma, 'wp': wp, 'cut': float(cut)}
                rows.append(row | {k: float(v[i]) for k, v in cols.items()})
    return pd.DataFrame(rows)


def evaluate_run(
    run, ac: dict, split: atm.Split, smearings_cfg: list, device: torch.device
) -> pd.DataFrame:
    """All smearings of one run's best checkpoint on the test file, as rows of :func:`fixed_cut_metrics`."""
    run_dir = Path(run.run_dir)
    run_cfg = rc.find_run_config(run_dir)
    ckpt = rc.resolve_checkpoint(run_dir, run_cfg, 'best')
    inf = ac['inference']
    variables = OmegaConf.to_container(run_cfg.variables, resolve=True)
    dataset = DatasetCatCon(
        file_path=str(split.path),
        variables=variables,
        global_object=run_cfg.global_object,
        constituent_objects=list(run_cfg.constituent_objects),
        norm_dict=rc._load_yaml(run_cfg.get('norm_dict_path')),
        class_dict=rc._load_yaml(run_cfg.get('class_dict_path')),
    )
    loader = make_batch_dataloader(
        dataset,
        batch_size=inf['batch_size'],
        shuffle=False,
        num_workers=inf['num_workers'],
        pin_memory=(device.type == 'cuda'),
        prefetch_factor=2,
        max_rows=inf.get('max_jets'),
    )
    smearings = resolve_smearings(variables, run_cfg.global_object, smearings_cfg)
    start = time.time()
    discs = smeared_discriminants(
        rc.build_module(run_cfg, ckpt),
        loader,
        smearings,
        [float(s) for s in ac['sigmas']],
        dataset._norm,  # the statistics the dataset normalised with
        run_cfg.global_object,
        ac['fractions'],
        device,
        int(ac['seed']),
        inf['precision'],
    )
    n = len(discs[(NOMINAL, 0.0)])
    elapsed = time.time() - start
    print(
        f'{run.arm} seed {run.seed}: {n:,} jets x {len(discs)} variants in {elapsed:.0f} s ({n * len(discs) / elapsed:,.0f} jets/s)'
    )
    mask = split.mask[:n]  # n < the file's length with inference.max_jets
    truth = split.jets['HadronConeExclTruthLabelID'][:n][mask]
    masks = {f: truth == rc.TRUTH_ID[f] for f in rc.FLAVOURS}
    df = fixed_cut_metrics(
        {k: v[mask] for k, v in discs.items()},
        masks,
        [float(w) for w in ac['working_points']],
    )
    return df.assign(
        arm=run.arm,
        seed=run.seed,
        best_epoch=run.best_epoch,
        run_dir=run.run_dir,
        checkpoint=str(ckpt),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--config', type=Path, required=True, help='YAML config')
    parser.add_argument(
        '--part', default='0/1', help='this process takes runs i, i+n, ... ("i/n")'
    )
    parser.add_argument(
        '--limit',
        type=int,
        default=None,
        help='only the first N runs of this part (timing)',
    )
    parser.add_argument(
        '--out-dir', type=Path, default=None, help='overrides out_dir of the config'
    )
    args = parser.parse_args()

    ac = OmegaConf.to_container(
        OmegaConf.load(args.config)['smearing_robustness'], resolve=True
    )
    out_dir = Path(args.out_dir or ac['out_dir']) / 'per_run'
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_float32_matmul_precision('high')
    commit = subprocess.run(
        ['git', 'rev-parse', 'HEAD'], capture_output=True, text=True
    ).stdout.strip()
    # code not in that commit: the output was not written by the commit alone
    dirty = subprocess.run(
        ['git', 'status', '--porcelain', '--', 'scripts', 'src'],
        capture_output=True,
        text=True,
    ).stdout.splitlines()

    index, count = (int(x) for x in args.part.split('/'))
    runs = list(pae.select_runs(ac).itertuples())[index::count][: args.limit]
    split = atm.Split(Path(ac['test_file']), ac)
    for run in runs:
        slug = (
            re.sub(r'[^A-Za-z0-9]+', '_', '/'.join(Path(run.run_dir).parts[-3:]))
            .strip('_')
            .lower()
        )
        csv = out_dir / f'{slug}.csv'
        if csv.exists():
            print(f'skip {slug}: {csv} exists')
            continue
        df = evaluate_run(run, ac, split, ac['smearings'], device)
        meta = {
            'checkpoint': df.checkpoint.iloc[0],
            'git_commit': commit,
            'git_uncommitted': dirty,
            'seed': ac['seed'],
            'config': str(args.config),
        }
        (out_dir / f'{slug}.yaml').write_text(yaml.safe_dump(meta, sort_keys=False))
        df.drop(columns='checkpoint').to_csv(csv, index=False)
        print(f'saved {csv}')


if __name__ == '__main__':
    main()
