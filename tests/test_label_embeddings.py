"""Runs, best epoch, outlier rule and run table of scripts/label_embeddings.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import label_embeddings as le  # noqa: E402

CASES = {'ce': {'jet_contrastive': False, 'dropout': False}}


def test_mad_rule_flags_only_the_far_run():
    ce_drop = pd.Series([0.6626, 0.6280, 0.6529, 0.6216, 0.6289, 0.6222])
    assert le.mad_outliers(ce_drop, 3.0).tolist() == [
        True,
        False,
        False,
        False,
        False,
        False,
    ]
    assert not le.mad_outliers(
        pd.Series([0.6211, 0.6326, 0.6202, 0.6235, 0.6301, 0.6275]), 3.0
    ).any()
    assert not le.mad_outliers(
        pd.Series([0.62] * 5 + [0.70]), 3.0
    ).any()  # no spread: nothing flagged


def test_outliers_are_judged_within_each_training_and_case():
    runs = pd.DataFrame({'training': ['a'] * 6 + ['b'] * 6, 'case': 'ce', 'run_dir': ''},
                        index=[f'r{i}' for i in range(12)])  # fmt: skip
    ce = [0.6626, 0.6280, 0.6529, 0.6216, 0.6289, 0.6222]
    metas = {
        f'r{i}': {'best_epoch': 0, 'best_val_ce': v}
        for i, v in enumerate(ce + [v + 0.03 for v in ce])
    }
    table = le.run_table(runs, metas, 3.0)
    assert table.index[table.outlier].tolist() == [
        'r0',
        'r6',
    ]  # the far run of each training, not training b whole


def test_runs_skip_failed_attempts_and_carry_training_and_pretraining(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        le.pcg, 'check_run', lambda run_dir, spec: {'pretraining': 'p0'}
    )
    for cell, name in (
        ('ft_a', 'seed_42'),
        ('ft_a', 'seed_424_OOM_20261126'),
        ('ft_b', 'seed_42'),
    ):
        (tmp_path / 's1' / cell / name).mkdir(parents=True)
    finetune = {
        'encoder': 'finetune',
        'stages': [tmp_path / 's1', tmp_path / 's2'],
        'cells': {'ce': ['ft_a', 'ft_b']},
    }
    runs = le.find_runs({'finetune': finetune}, CASES)
    assert runs.index.tolist() == [
        'finetune_ft_a_s42',
        'finetune_ft_b_s42',
    ]  # same seed, kept apart by the cell
    assert set(runs.training) == {'finetune'} and set(runs.pretraining) == {'p0'}
    with pytest.raises(ValueError, match='listed twice'):
        le.find_runs(
            {'finetune': {**finetune, 'stages': [tmp_path / 's1', tmp_path / 's1']}},
            CASES,
        )


def test_best_epoch_reads_the_monitor(tmp_path):
    csv = tmp_path / 'metrics.csv'
    csv.write_text(
        'epoch,val/head/loss_ce,train/loss\n0,0.70,\n0,,1.0\n1,0.62,\n2,0.65,\n'
    )
    assert le.best_epoch(csv, 'val/head/loss_ce') == (1, 0.62)


def test_run_status_reads_run_info(tmp_path):
    assert (
        le.run_status(tmp_path) == 'unknown'
    )  # no run_info.yaml: training never got that far
    (tmp_path / 'run_info.yaml').write_text('status: completed\nseed: 1\n')
    assert le.run_status(tmp_path) == 'completed'
