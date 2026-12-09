"""scripts/paper_fig_*.py: the paper figures, on toy runs written in a temporary folder.

Every config here is built by the test itself; nothing depends on the configs in paper/figure_configs.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import paper_fig_downstream as pfd  # noqa: E402
import paper_fig_epochs as pfe  # noqa: E402
import paper_fig_model as pfm  # noqa: E402
import paper_fig_pretrain as pfp  # noqa: E402
import paper_figures_common as pfc  # noqa: E402

LATENT = ['val/aggregator/effective_rank', 'val/aggregator/uniformity']


def write_run(
    stage: Path, cell: str, seed: int, cols: dict, status: str = 'completed'
) -> Path:
    """A run folder as the trainer writes it; each metric in its own row of an epoch, plus a training row."""
    run_dir = stage / cell / f'seed_{seed}'
    csv = run_dir / cell / 'version_0' / 'metrics.csv'
    csv.parent.mkdir(parents=True)
    rows = []
    n = len(next(iter(cols.values())))
    for e in range(n):
        rows.append({'epoch': e, 'train/loss': 1.0})
        for name, values in cols.items():
            rows.append({'epoch': e, name: values[e]})
    pd.DataFrame(rows).to_csv(csv, index=False)
    (run_dir / 'run_info.yaml').write_text(f'status: {status}\n')
    return run_dir


def test_val_table_merges_the_rows_of_an_epoch_and_counts_from_one(tmp_path):
    run = write_run(tmp_path, 'c', 1, {'val/a': [3.0, 2.0], 'val/b': [5.0, 4.0]})
    t = pfc.val_table(run, epoch_offset=1)
    assert t.index.tolist() == [1, 2]
    assert t['val/a'].tolist() == [3.0, 2.0] and t['val/b'].tolist() == [5.0, 4.0]
    assert 'train/loss' not in t


def test_seed_dirs_skips_folders_that_are_not_runs(tmp_path):
    for name in ['seed_42', 'seed_7', 'seed_424_OOM_20261126']:
        (tmp_path / 'c' / name).mkdir(parents=True)
    assert [p.name for p in pfc.seed_dirs(tmp_path, 'c')] == ['seed_7', 'seed_42']


def test_mean_sem_keeps_the_epochs_every_run_reached():
    a = pd.Series([1.0, 2.0, 3.0], index=[1, 2, 3])
    b = pd.Series([3.0, 4.0], index=[1, 2])
    m = pfc.mean_sem([a, b])
    assert m.index.tolist() == [1, 2]
    assert m['mean'].tolist() == [2.0, 3.0]
    assert m['sem'].tolist() == pytest.approx([1.0, 1.0])  # std sqrt(2) / sqrt(2 runs)


def test_check_keys_names_the_missing_and_the_unknown_keys():
    with pytest.raises(
        KeyError, match=r"missing key\(s\) \['b'\], unknown key\(s\) \['c'\]"
    ):
        pfc.check_keys({'a': 1, 'c': 2}, {'a', 'b'}, 'texts')


def test_reference_best_needs_the_expected_number_of_runs(tmp_path):
    for s in (1, 2):
        f = tmp_path / f'seed_{s}' / 'metrics.csv'
        f.parent.mkdir()
        pd.DataFrame({'loss': [0.7, 0.6 + s / 100, 0.65]}).to_csv(f, index=False)
    pattern = str(tmp_path / 'seed_*' / 'metrics.csv')
    assert pfc.reference_best(pattern, 'loss', 2).tolist() == pytest.approx(
        [0.61, 0.62]
    )
    with pytest.raises(FileNotFoundError):
        pfc.reference_best(pattern, 'loss', 3)


def test_spearman_is_one_for_a_monotonic_relation():
    assert pfc.spearman([1, 2, 3, 4], [0.1, 0.5, 0.6, 9.0]) == pytest.approx(1.0)
    assert pfc.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)


# ---- pretraining figure -----------------------------------------------------------------------------------------


def pretrain_cfg(tmp_path: Path) -> dict:
    stage = tmp_path / 'stage'
    obj = {
        f'val/{e}/{m}': [3.0, 2.0, 1.5]
        for e in ('tracks_embedding', 'jets_embedding')
        for m in ('loss_contrastive', 'effective_rank', 'uniformity')
    }
    for seed, scale in [(1, 1.0), (2, 1.2)]:
        write_run(
            stage,
            'p0',
            seed,
            {k: [v * scale for v in vs] for k, vs in obj.items()}
            | {c: [9.0] * 3 for c in LATENT},
        )
    agg = {'val/aggregator/loss_contrastive': [1.0, 0.5, 0.2]} | {
        c: [5.0, 6.0, 7.0] for c in LATENT
    }
    write_run(stage, 'p2', 1, agg)
    write_run(
        stage, 'p2', 3, {k: [10 * v for v in vs] for k, vs in agg.items()}
    )  # the damaged seed
    return {
        'stage': str(stage),
        'out_dir': str(tmp_path / 'out'),
        'filename': 'pretrain',
        'formats': ['png'],
        'figsize': [6, 5],
        'epoch_offset': 1,
        'band_alpha': 0.2,
        'damaged_line': {'lw': 0.5},
        'ylim': {},
        'recipes': {
            'p0': {
                'cell': 'p0',
                'colour': 'C0',
                'damaged': [],
                'untrained': ['aggregator'],
            },
            'p2': {'cell': 'p2', 'colour': 'C2', 'damaged': [3], 'untrained': []},
        },
        'embeddings': ['tracks_embedding', 'jets_embedding', 'aggregator'],
        'rows': {
            'loss': 'val/{embedding}/loss_contrastive',
            'erank': 'val/{embedding}/effective_rank',
        },
        'texts': {
            'column': {
                'tracks_embedding': 't',
                'jets_embedding': 'j',
                'aggregator': 'g',
            },
            'ylabel': {'loss': 'l', 'erank': 'r'},
            'xlabel': 'x',
            'recipe': {'p0': 'P0', 'p2': 'P2'},
            'band': 'b',
            'damaged': 'd',
            'untrained': 'u',
        },
    }


def test_pretrain_figure_leaves_the_damaged_seed_out_of_the_mean(tmp_path):
    cfg = pretrain_cfg(tmp_path)
    paths = pfp.plot(cfg)
    assert [p.name for p in paths] == ['pretrain.png'] and paths[0].stat().st_size > 0
    last = pd.read_csv(tmp_path / 'out' / 'pretrain_last_epoch.csv')
    p2 = last[(last['recipe'] == 'p2') & (last['row'] == 'loss')]
    assert p2['mean'].tolist() == [0.2] and p2['n'].tolist() == [
        1
    ]  # seed 3 not averaged
    p0 = last[
        (last['recipe'] == 'p0')
        & (last['embedding'] == 'tracks_embedding')
        & (last['row'] == 'loss')
    ]
    assert p0['mean'].tolist() == pytest.approx([1.65]) and p0['n'].tolist() == [2]
    assert (
        last[last['recipe'] == 'p0']['embedding'].tolist().count('aggregator') == 1
    )  # no loss row


def test_pretrain_figure_refuses_a_damaged_seed_that_has_no_run(tmp_path):
    cfg = pretrain_cfg(tmp_path)
    cfg['recipes']['p2']['damaged'] = [99]
    with pytest.raises(KeyError, match='99'):
        pfp.plot(cfg)


# ---- downstream figures -----------------------------------------------------------------------------------------


def downstream_cfg(tmp_path: Path) -> dict:
    stage = tmp_path / 'stage'
    rng = np.random.default_rng(1)
    for cell in ['sc', 'sc_d', 'ft', 'ft_d']:
        for seed in (1, 2, 3):
            ce = list(0.7 - 0.01 * np.arange(5) + rng.uniform(0, 0.005, 5))
            write_run(
                stage,
                cell,
                seed,
                {'val/ce': ce} | {c: list(rng.uniform(1, 2, 5)) for c in LATENT},
            )
    write_run(
        stage,
        'ft_d',
        4,
        {'val/ce': [0.9] * 2} | {c: [1.0] * 2 for c in LATENT},
        status='running',
    )
    ref = tmp_path / 'ref'
    for s in (1, 2):
        (ref / f'seed_{s}').mkdir(parents=True)
        pd.DataFrame({'loss': [0.7, 0.66]}).to_csv(
            ref / f'seed_{s}' / 'metrics.csv', index=False
        )
    return {
        'stage': str(stage),
        'out_dir': str(tmp_path / 'out'),
        'formats': ['png'],
        'epoch_offset': 1,
        'include_unfinished': False,
        'band_alpha': 0.2,
        'legend_ncol': 3,
        'star': {'marker': '*'},
        'columns': {'ce': 'val/ce', 'r': LATENT[0], 'u': LATENT[1]},
        'cases': {
            'sc': {
                'cells': {'no': 'sc', 'yes': 'sc_d'},
                'pretraining': 'none',
                'strategy': 'scratch',
            },
            'ft': {
                'cells': {'no': 'ft', 'yes': 'ft_d'},
                'pretraining': 'p0',
                'strategy': 'finetune',
            },
        },
        'dropout': {
            'no': {'offset': -0.1, 'marker': 'o', 'filled': True},
            'yes': {'offset': 0.1, 'marker': 'D', 'filled': False},
        },
        'colours': {'none': 'k', 'p0': 'C0'},
        'markers': {'scratch': 'o', 'finetune': 's'},
        'linestyles': {'scratch': '-', 'finetune': '-'},
        'reference': {
            'metrics_glob': str(ref / 'seed_*' / 'metrics.csv'),
            'column': 'loss',
            'n_runs': 2,
            'colour': '0.5',
            'band_alpha': 0.3,
        },
        'summary': {
            'filename': 'summary',
            'figsize': [5, 3],
            'ylim': [0.6, 0.68],
            'jitter': 0.05,
            'run_marker': {'marker': 'o', 'ms': 2},
        },
        'geometry': {
            'filename': 'geometry',
            'figsize': [5, 3],
            'panels': ['r', 'u'],
            'ylim': [0.6, 0.8],
            'marker': {'ms': 4},
            'legend_ncol': 4,
        },
        'val_ce': {'filename': 'val_ce', 'figsize': [5, 3], 'ylim': [0.6, 0.75]},
        'latent': {
            'filename': 'latent_{dropout}',
            'trainings': ['yes'],
            'figsize': [5, 3],
            'panels': [['r', 'u']],
        },
        'texts': {
            'case': {'sc': 'From\nscratch', 'ft': 'Fine-tuned\nfrom P0'},
            'pretraining': {'none': 'none', 'p0': 'P0'},
            'strategy': {'scratch': 's', 'finetune': 'f'},
            'dropout': {'no': 'no', 'yes': 'yes'},
            'reference': 'GN2',
            'summary': {'ylabel': 'y', 'off_scale': '{mean:.3f}', 'run': 'run'},
            'geometry': {'ylabel': 'y', 'xlabel': {'r': 'rank', 'u': 'unif'}},
            'val_ce': {
                'ylabel': 'y',
                'xlabel': 'x',
                'title': {'no': 'a', 'yes': 'b'},
                'star': 's',
            },
            'latent': {
                'title': {'r': 'R', 'u': 'U'},
                'ylabel': {'r': 'r', 'u': 'u'},
                'xlabel': 'x',
                'star': 's',
            },
        },
    }


def test_downstream_runs_leave_out_unfinished_runs(tmp_path, capsys):
    cfg = downstream_cfg(tmp_path)
    runs = pfc.load_runs(cfg)
    assert len(runs) == 12 and all(r.completed for r in runs)
    assert 'seed_4' in capsys.readouterr().out
    cfg['include_unfinished'] = True
    assert len(pfc.load_runs(cfg)) == 13


def test_downstream_summary_and_geometry_are_written(tmp_path):
    cfg = downstream_cfg(tmp_path)
    pfc.check_downstream_texts(cfg)
    ref = pfc.reference_best(cfg['reference']['metrics_glob'], 'loss', 2)
    runs = pfc.load_runs(cfg)
    assert pfd.plot_summary(runs, ref, cfg)[0].stat().st_size > 0
    summary = pd.read_csv(tmp_path / 'out' / 'summary.csv')
    assert summary['n'].tolist() == [3, 3, 3, 3]
    best = [
        pfc.best_row(r, 'val/ce')['val/ce']
        for r in runs
        if r.case == 'ft' and r.dropout == 'no'
    ]
    row = summary[(summary['case'] == 'ft') & (summary['dropout'] == 'no')]
    assert row['mean'].tolist() == pytest.approx([np.mean(best)])
    assert pfd.plot_geometry(runs, ref, cfg)[0].stat().st_size > 0
    corr = pd.read_csv(tmp_path / 'out' / 'geometry_correlation.csv')
    assert (
        corr['dropout'].tolist() == ['all', 'no', 'yes'] * 2
        and corr['n'].tolist() == [12, 6, 6] * 2
    )


def test_epoch_figures_are_written(tmp_path):
    cfg = downstream_cfg(tmp_path)
    ref = pfc.reference_best(cfg['reference']['metrics_glob'], 'loss', 2)
    runs = pfc.load_runs(cfg)
    assert pfe.plot_val_ce(runs, ref, cfg)[0].name == 'val_ce.png'
    assert pfe.plot_latent(runs, cfg, 'yes')[0].name == 'latent_yes.png'


def test_downstream_texts_must_match_the_cases(tmp_path):
    cfg = downstream_cfg(tmp_path)
    cfg['texts']['case']['fr'] = 'typo'
    with pytest.raises(KeyError, match='texts.case'):
        pfc.check_downstream_texts(cfg)


# ---- model diagram ----------------------------------------------------------------------------------------------


def model_cfg(tmp_path: Path) -> dict:
    return {
        'out_dir': str(tmp_path / 'out'),
        'filename': 'model',
        'formats': ['png', 'pdf'],
        'width': 4,
        'xlim': [0, 40],
        'ylim': [0, 20],
        'rounding': 0.5,
        'styles': {'b': {'face': 'w', 'edge': 'k', 'lw': 1, 'text': 'k', 'size': 7}},
        'boxes': {
            'a': {'xy': [5, 10], 'wh': [8, 5], 'style': 'b'},
            'b': {'xy': [30, 10], 'wh': [8, 5], 'style': 'b'},
            'c': {'xy': [30, 2.5], 'wh': [6, 3], 'style': 'b'},
        },
        'arrow_styles': {
            'flow': {'arrowstyle': '-|>', 'colour': 'k', 'lw': 1, 'mutation_scale': 8}
        },
        'arrow_label': {'fontsize': 6},
        'arrows': [{'from': 'a', 'to': 'b', 'label': 'l'}, {'from': 'b', 'to': 'c'}],
        'labels': {'note': {'xy': [20, 18], 'kwargs': {'ha': 'center'}}},
        'texts': {
            'a': 'A',
            'b': 'B',
            'c': '$\\mathcal{L}$',
            'l': 'arrow',
            'note': 'note',
        },
    }


def test_model_diagram_is_written_at_its_width(tmp_path):
    paths = pfm.plot(model_cfg(tmp_path))
    assert [p.name for p in paths] == ['model.png', 'model.pdf']
    assert all(p.stat().st_size > 0 for p in paths)


def test_model_diagram_needs_one_text_per_box_arrow_label_and_label(tmp_path):
    cfg = model_cfg(tmp_path)
    del cfg['texts']['l']
    with pytest.raises(KeyError, match=r"missing key\(s\) \['l'\]"):
        pfm.plot(cfg)


def test_arrow_sides_follow_the_layout():
    a, b, c = {'xy': [0, 0]}, {'xy': [10, 1]}, {'xy': [1, -10]}
    assert pfm.default_sides(a, b) == ('right', 'left')
    assert pfm.default_sides(b, a) == ('left', 'right')
    assert pfm.default_sides(a, c) == ('bottom', 'top')
    assert pfm.anchor({'xy': [10, 5], 'wh': [4, 2]}, 'top') == (10, 6)
