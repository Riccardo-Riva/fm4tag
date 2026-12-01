"""GN2's validation cross-entropy, without and with class weights, from one salt prediction file.

fm4tag's SSL-campaign runs report the validation CE without class weights, while salt logs only the class-weighted
one; this gives GN2's unweighted value on the same validation file.  The class-weighted value is computed the same
way as salt's loss (torch cross entropy with ``weight``, mean reduction: sum of w_y * nll / sum of w_y) and must
reproduce the ``val_loss`` in the checkpoint's file name: that checks the label order and the file.

Writes one CSV row: seed, checkpoint, n_jets, ce, ce_class_weighted, salt_val_loss.

Usage::

    python gn2_val_ce.py --predictions <ckpt>__test_pp_output_val.h5 --class-dict <run>/class_dict.yaml \\
        --prefix <salt model name> --seed 42 --checkpoint <ckpt path> --out val_ce.csv
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401 -- registers the LZ4 filter salt's prediction files are written with
import numpy as np
import yaml

# salt's output names of the four classes, in flavour_label order (class_names: bjets, cjets, ujets, taujets).
OUTPUTS = ('pb', 'pc', 'pu', 'ptau')


def cross_entropies(
    labels: np.ndarray, probs: np.ndarray, weights: np.ndarray
) -> tuple[float, float]:
    """Mean negative log-likelihood of the true class, unweighted and class-weighted.

    Args:
        labels: (N,) class index of each jet.
        probs: (N, C) predicted probabilities.
        weights: (C,) weight of each class.

    Returns:
        The unweighted and the class-weighted cross-entropy.
    """
    nll = -np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, None))
    w = weights[labels]
    return float(nll.mean()), float((w * nll).sum() / w.sum())


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--class-dict', type=Path, required=True)
    parser.add_argument(
        '--prefix', required=True, help='model name before _pb/_pc/... columns'
    )
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    with h5py.File(args.predictions, 'r') as f:
        jets = f['jets']
        labels = jets['flavour_label'].astype(np.int64)
        probs = np.stack(
            [jets[f'{args.prefix}_{o}'].astype(np.float64) for o in OUTPUTS], axis=1
        )
    class_dict = yaml.safe_load(args.class_dict.read_text())
    weights = np.asarray(class_dict['jets']['flavour_label'], dtype=np.float64)
    ce, ce_weighted = cross_entropies(labels, probs, weights)
    logged = float(re.search(r'val_loss=([0-9.]+)\.ckpt', args.checkpoint).group(1))
    row = {
        'seed': args.seed,
        'checkpoint': args.checkpoint,
        'n_jets': len(labels),
        'ce': f'{ce:.6f}',
        'ce_class_weighted': f'{ce_weighted:.6f}',
        'salt_val_loss': logged,
    }
    with args.out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    print(row)
    if abs(ce_weighted - logged) > 5e-4:
        raise SystemExit(
            f'class-weighted CE {ce_weighted:.5f} does not reproduce salt val_loss {logged}'
        )


if __name__ == '__main__':
    main()
