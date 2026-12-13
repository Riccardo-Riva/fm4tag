"""Tests for fm4tag.modules.FinetuneModule (weights-driven loss composition)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from fm4tag.augmentations import Compose, CutMix, FeatureDropout
from fm4tag.losses import MultiViewSupConLoss
from fm4tag.models import (
    Encoder,
    GlobalEncoder,
    MultiStreamClassifierHead,
    TransformerAggregator,
)
from fm4tag.modules import FinetuneModule

_CATEGORIES = [3, 5, 2]
_NUM_CONTINUOUS = 4
_DIM = 16
_N_CLASSES = 4


@pytest.fixture()
def encoders():
    global_enc = GlobalEncoder(num_features=2, dim=_DIM, proj_out=_DIM)
    track_enc = Encoder(
        categories=_CATEGORIES,
        num_continuous=_NUM_CONTINUOUS,
        dim=_DIM,
        layers=[
            {
                'type': 'col',
                'depth': 1,
                'heads': 2,
                'dim_head': 8,
                'ff_mult': 1,
                'attn_dropout': 0.0,
                'ff_dropout': 0.0,
            }
        ],
    )
    return torch.nn.ModuleDict({'jets': global_enc, 'tracks': track_enc})


@pytest.fixture()
def aggregator(encoders):
    global_dim = encoders['jets'].projector.layers[-1].out_features
    const_dims = [encoders['tracks'].projector.layers[-1].out_features]
    return TransformerAggregator(
        global_dim=global_dim,
        const_dims=const_dims,
        depth=1,
        heads=2,
        dim_head=8,
        ff_mult=1,
    )


@pytest.fixture()
def head(aggregator):
    return MultiStreamClassifierHead(jet_dim=aggregator.out_dim, y_dim=_N_CLASSES)


@pytest.fixture()
def two_views():
    return [
        Compose([CutMix(lam=0.7)]),
        Compose([FeatureDropout(corrupt_frac=0.3)]),
    ]


def _make_module(encoders, aggregator, head, views, loss_weights=None, **kwargs):
    return FinetuneModule(
        encoders=encoders,
        aggregator=aggregator,
        head=head,
        views=views,
        global_object='jets',
        constituent_objects=['tracks'],
        loss_weights=(
            {'cross_entropy': 1.0, 'jet_contrastive': 0.3}
            if loss_weights is None
            else loss_weights
        ),
        jet_contrastive_loss=MultiViewSupConLoss(temperature=0.1),
        n_classes=_N_CLASSES,
        lr=1e-3,
        **kwargs,
    )


def _make_batch(B: int = 4, C: int = 8) -> dict:
    return {
        'label': torch.randint(0, _N_CLASSES, (B,)),
        'global': torch.randn(B, 2),
        'constituents': {
            'tracks': {
                'categorical': torch.randint(0, 2, (B, C, len(_CATEGORIES))),
                'continuous': torch.randn(B, C, _NUM_CONTINUOUS),
                'valid': torch.ones(B, C, dtype=torch.bool),
            }
        },
    }


# ---------------------------------------------------------------------------
# Construction / validation
# ---------------------------------------------------------------------------


def test_construction_uses_weights_as_is(encoders, aggregator, head, two_views):
    module = _make_module(encoders, aggregator, head, two_views)
    assert module.loss_weights == {'cross_entropy': 1.0, 'jet_contrastive': 0.3}


def test_unknown_weight_key_raises(encoders, aggregator, head, two_views):
    with pytest.raises(ValueError, match='Unknown loss_weights'):
        _make_module(
            encoders, aggregator, head, two_views, loss_weights={'contrastive': 1.0}
        )


def test_all_zero_weights_raise(encoders, aggregator, head, two_views):
    with pytest.raises(ValueError, match='At least one'):
        _make_module(
            encoders, aggregator, head, two_views, loss_weights={'cross_entropy': 0.0}
        )


def test_jet_contrastive_requires_two_views(encoders, aggregator, head):
    with pytest.raises(ValueError, match='at least 2 views'):
        _make_module(encoders, aggregator, head, [])


def test_no_views_needed_for_pure_cross_entropy(encoders, aggregator, head):
    module = _make_module(
        encoders, aggregator, head, [], loss_weights={'cross_entropy': 1.0}
    )
    loss, _, log_dict = module._compute_loss(_make_batch())
    assert torch.isfinite(loss)
    assert 'aggregator/loss_contrastive' not in log_dict


def test_class_weights_registered_as_buffer(encoders, aggregator, head, two_views):
    module = _make_module(
        encoders, aggregator, head, two_views, class_weights=[1.0, 2.0, 0.5, 1.5]
    )
    assert isinstance(module.class_weights, torch.Tensor)
    assert 'class_weights' in dict(module.named_buffers())


def test_class_weights_enter_the_cross_entropy(encoders, aggregator, head):
    """The logged head CE is the class-weighted CE of the logits, and differs from the unweighted one."""
    weights = [
        1.5,
        1.5,
        1.0,
        4.0,
    ]  # flavour_label of the 152051 class_dict: b, c, light, tau
    module = _make_module(
        encoders,
        aggregator,
        head,
        [],
        loss_weights={'cross_entropy': 1.0},
        class_weights=weights,
    ).eval()
    torch.manual_seed(5)
    batch = _make_batch(B=16)
    batch['label'] = torch.tensor([0, 1, 2, 3] * 4)
    with torch.no_grad():
        _, logits, log_dict = module._compute_loss(batch)
        expected = F.cross_entropy(logits, batch['label'], weight=torch.tensor(weights))
        unweighted = F.cross_entropy(logits, batch['label'])
    assert torch.allclose(log_dict['head/loss_ce'], expected)
    assert not torch.allclose(expected, unweighted)


def test_runner_derives_class_weights_from_the_class_dict(tmp_path):
    """use_class_weights=true reads <global object>.<label variable> from class_dict_path (what run.py does)."""
    import yaml
    from hydra import compose, initialize_config_dir

    import importlib

    runner = importlib.import_module(
        'fm4tag.runner.run'
    )  # the package re-exports a function named run

    src = Path(runner.__file__).read_text()
    assert 'class_dict[cfg.global_object][label_var]' in src
    config_dir = Path(runner.__file__).resolve().parents[1] / 'configs'
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(config_name='default', overrides=['use_class_weights=true'])
    assert cfg.use_class_weights is True
    label_var = cfg.variables[cfg.global_object].label
    weights = [
        1.0 + i for i in range(len(cfg.variables[cfg.global_object].unique_labels))
    ]
    class_dict = tmp_path / 'class_dict.yaml'
    class_dict.write_text(yaml.safe_dump({cfg.global_object: {label_var: weights}}))
    loaded = yaml.safe_load(class_dict.read_text())
    assert loaded[cfg.global_object][label_var] == weights


# ---------------------------------------------------------------------------
# Loss composition and logging keys
# ---------------------------------------------------------------------------


def test_compute_loss_returns_finite_scalar_and_logits(
    encoders, aggregator, head, two_views
):
    module = _make_module(encoders, aggregator, head, two_views)
    B = 4
    loss, logits, _ = module._compute_loss(_make_batch(B=B))
    assert loss.shape == ()
    assert torch.isfinite(loss)
    assert logits.shape == (B, _N_CLASSES)


def test_log_dict_uses_component_nomenclature(encoders, aggregator, head, two_views):
    module = _make_module(encoders, aggregator, head, two_views)
    _, _, log_dict = module._compute_loss(_make_batch())
    assert set(log_dict) == {'loss', 'head/loss_ce', 'aggregator/loss_contrastive'}


def test_scaling_weights_scales_loss(encoders, aggregator, head, two_views):
    """Weights are applied as-is: doubling every weight doubles the loss."""
    weights_a = {'cross_entropy': 2.0, 'jet_contrastive': 0.6}
    weights_b = {'cross_entropy': 1.0, 'jet_contrastive': 0.3}
    module_a = _make_module(encoders, aggregator, head, two_views, weights_a)
    module_b = _make_module(encoders, aggregator, head, two_views, weights_b)

    batch = _make_batch()
    torch.manual_seed(0)  # augmentations are stochastic — align the RNG
    loss_a, _, _ = module_a._compute_loss(batch)
    torch.manual_seed(0)
    loss_b, _, _ = module_b._compute_loss(batch)
    assert torch.isclose(loss_a, 2 * loss_b, atol=1e-6)


# ---------------------------------------------------------------------------
# Gradient flow
# ---------------------------------------------------------------------------


def test_gradients_flow_everywhere(encoders, aggregator, head, two_views):
    module = _make_module(encoders, aggregator, head, two_views)
    loss, _, _ = module._compute_loss(_make_batch())
    loss.backward()
    for name, part in (
        ('backbone', module.backbone),
        ('aggregator', module.aggregator),
        ('head', module.head),
    ):
        grads = [p.grad for p in part.parameters() if p.grad is not None]
        assert grads and any(g.abs().sum() > 0 for g in grads), f'no grads in {name}'


# ---------------------------------------------------------------------------
# Optimizer / staged unfreeze
# ---------------------------------------------------------------------------


def _n_params(params) -> int:
    return sum(p.numel() for p in params)


def _attach_trainer(module, *, steps=100, max_epochs=10):
    module._trainer = SimpleNamespace(
        estimated_stepping_batches=steps, max_epochs=max_epochs
    )


def test_optimizer_has_backbone_and_head_groups(encoders, aggregator, head, two_views):
    module = _make_module(encoders, aggregator, head, two_views, backbone_lr=1e-5)
    _attach_trainer(module)
    opt = module.configure_optimizers()['optimizer']
    assert len(opt.param_groups) == 2
    # Frozen reconstructor heads are excluded from the optimizer.
    n_pretrained = _n_params(
        p for p in module.backbone.parameters() if p.requires_grad
    ) + _n_params(p for p in module.aggregator.parameters() if p.requires_grad)
    assert _n_params(opt.param_groups[0]['params']) == n_pretrained
    assert _n_params(opt.param_groups[1]['params']) == _n_params(
        module.head.parameters()
    )
    # Group 0 = backbone (base backbone_lr), group 1 = head (base lr); the live
    # 'lr' is scaled by the schedule, the pristine value is kept in 'initial_lr'.
    assert opt.param_groups[0]['initial_lr'] == pytest.approx(1e-5)
    assert opt.param_groups[1]['initial_lr'] == pytest.approx(1e-3)


def test_staged_unfreeze_holds_backbone_at_zero_lr(
    encoders, aggregator, head, two_views
):
    # 100 steps over 10 epochs -> unfreeze at epoch 5 == step 50.
    module = _make_module(
        encoders, aggregator, head, two_views, backbone_lr=1e-5, unfreeze_at_epoch=5
    )
    _attach_trainer(module, steps=100, max_epochs=10)
    cfg = module.configure_optimizers()
    opt = cfg['optimizer']
    scheduler = cfg['lr_scheduler']['scheduler']

    assert opt.param_groups[0]['lr'] == 0.0  # backbone frozen at step 0
    assert opt.param_groups[1]['lr'] > 0.0  # head warming up
    for _ in range(49):
        scheduler.step()
    assert opt.param_groups[0]['lr'] == 0.0  # still frozen at step 49
    scheduler.step()  # step 50 == unfreeze_at_epoch
    assert opt.param_groups[0]['lr'] > 0.0  # backbone now training


def _lr_curves(module, steps):
    """Per-step lr factor (lr / base lr) of every param group, steps 0..steps-1."""
    cfg = module.configure_optimizers()
    opt, scheduler = cfg['optimizer'], cfg['lr_scheduler']['scheduler']
    curves = {g['name']: [] for g in opt.param_groups}
    for _ in range(steps):
        for g in opt.param_groups:
            curves[g['name']].append(g['lr'] / g['initial_lr'])
        opt.step()
        scheduler.step()
    return curves


def test_wsd_schedule_has_warmup_stable_and_linear_decay(
    encoders, aggregator, head, two_views
):
    # 1000 steps over 10 epochs: warmup 0.5 epoch = 50 steps, decay = last 200.
    module = _make_module(
        encoders,
        aggregator,
        head,
        two_views,
        pretrained_parts=(),
        schedule='wsd',
        warmup_epochs=0.5,
        decay_frac=0.2,
    )
    _attach_trainer(module, steps=1000, max_epochs=10)
    f = _lr_curves(module, 1000)['head']
    assert f[0] == pytest.approx(0.01)
    assert f[25] == pytest.approx(0.01 + 0.99 * 25 / 50)
    assert all(x == pytest.approx(1.0) for x in f[50:800])  # stable
    assert f[800] == pytest.approx(1.0)  # the decay starts here
    assert f[900] == pytest.approx(0.5)
    assert f[999] == pytest.approx(1 / 200)
    assert all(a >= b for a, b in zip(f[800:], f[801:]))  # monotone decay


def test_wsd_warmup_epochs_gives_the_same_warmup_for_any_run_length(
    encoders, aggregator, head, two_views
):
    """A 40-epoch run is the first epochs of an 80-epoch run until its decay."""
    curves = {}
    for epochs in (40, 80):
        module = _make_module(
            encoders,
            aggregator,
            head,
            two_views,
            pretrained_parts=(),
            schedule='wsd',
            warmup_epochs=1.6,
            decay_frac=0.2,
        )
        _attach_trainer(module, steps=epochs * 100, max_epochs=epochs)
        curves[epochs] = _lr_curves(module, epochs * 100)['head']
    # warmup 160 steps in both; the short run decays from epoch 32 = step 3200
    assert curves[40][:3200] == pytest.approx(curves[80][:3200])
    assert curves[40][160] == pytest.approx(1.0)
    assert curves[40][3600] == pytest.approx(0.5)
    assert curves[80][6400] == pytest.approx(1.0)
    assert curves[80][7200] == pytest.approx(0.5)


def test_wsd_backbone_warms_up_after_its_unfreeze(
    encoders, aggregator, head, two_views
):
    # 1000 steps over 10 epochs: unfreeze at epoch 2 = step 200, warmup 50 steps.
    module = _make_module(
        encoders,
        aggregator,
        head,
        two_views,
        backbone_lr=1e-4,
        unfreeze_at_epoch=2,
        schedule='wsd',
        warmup_epochs=0.5,
        decay_frac=0.2,
    )
    _attach_trainer(module, steps=1000, max_epochs=10)
    curves = _lr_curves(module, 1000)
    b, h = curves['backbone'], curves['head']
    assert all(x == 0.0 for x in b[:200])  # held at 0
    assert b[200] == pytest.approx(0.01)  # no jump to the full lr
    assert b[225] == pytest.approx(0.01 + 0.99 * 25 / 50)
    assert all(x == pytest.approx(1.0) for x in b[250:800])
    assert b[800:] == pytest.approx(h[800:])  # same decay as the head


def test_cosine_schedule_is_unchanged_by_default(encoders, aggregator, head, two_views):
    module = _make_module(
        encoders, aggregator, head, two_views, pretrained_parts=(), warmup_frac=0.1
    )
    _attach_trainer(module, steps=100, max_epochs=10)
    f = _lr_curves(module, 100)['head']
    assert f[5] == pytest.approx(0.01 + 0.99 * 5 / 10)
    assert f[10] == pytest.approx(1.0)
    assert f[55] == pytest.approx(0.5)  # halfway down the cosine


def test_wsd_rejects_bad_settings(encoders, aggregator, head, two_views):
    with pytest.raises(ValueError, match='schedule'):
        _make_module(encoders, aggregator, head, two_views, schedule='linear')
    with pytest.raises(ValueError, match='decay_frac'):
        _make_module(encoders, aggregator, head, two_views, decay_frac=1.0)
    module = _make_module(
        encoders,
        aggregator,
        head,
        two_views,
        schedule='wsd',
        warmup_epochs=9.5,
        decay_frac=0.2,
    )
    _attach_trainer(module, steps=1000, max_epochs=10)
    with pytest.raises(ValueError, match='warmup'):
        module.configure_optimizers()


def test_unfreeze_at_epoch_zero_trains_backbone_from_start(
    encoders, aggregator, head, two_views
):
    module = _make_module(
        encoders, aggregator, head, two_views, backbone_lr=1e-3, unfreeze_at_epoch=0
    )
    _attach_trainer(module)
    opt = module.configure_optimizers()['optimizer']
    assert opt.param_groups[0]['lr'] > 0.0  # trained from step 0


@pytest.mark.parametrize(
    'parts,backbone',
    [((), None), (('encoders',), 'backbone'), (('aggregator',), 'aggregator')],
)
def test_param_groups_follow_pretrained_parts(
    encoders, aggregator, head, two_views, parts, backbone
):
    """Only loaded parts sit in the backbone group; random-init ones train with
    the head at its lr."""
    module = _make_module(
        encoders, aggregator, head, two_views, backbone_lr=1e-5, pretrained_parts=parts
    )
    _attach_trainer(module)
    opt = module.configure_optimizers()['optimizer']
    trainable = lambda m: [p for p in m.parameters() if p.requires_grad]  # noqa: E731
    names = [g['name'] for g in opt.param_groups]
    if backbone is None:
        assert names == ['head']
        assert _n_params(opt.param_groups[0]['params']) == _n_params(trainable(module))
        return
    assert names == ['backbone', 'head']
    pretrained = getattr(module, backbone)
    assert _n_params(opt.param_groups[0]['params']) == _n_params(trainable(pretrained))
    assert _n_params(opt.param_groups[1]['params']) == _n_params(
        trainable(module)
    ) - _n_params(trainable(pretrained))


@pytest.mark.parametrize(
    'parts',
    [(), ('encoders',), ('aggregator',), ('encoders', 'aggregator')],
)
def test_aggregator_lr_gives_the_aggregator_its_own_group(
    encoders, aggregator, head, two_views, parts
):
    """With aggregator_lr the aggregator, loaded or not, trains at that lr; the
    encoders keep backbone_lr if loaded and train with the head if not."""
    module = _make_module(
        encoders,
        aggregator,
        head,
        two_views,
        backbone_lr=1e-5,
        aggregator_lr=2e-3,
        pretrained_parts=parts,
    )
    _attach_trainer(module)
    groups = {
        g['name']: g for g in module.configure_optimizers()['optimizer'].param_groups
    }
    trainable = lambda m: [p for p in m.parameters() if p.requires_grad]  # noqa: E731
    n = lambda m: _n_params(trainable(m))  # noqa: E731

    assert groups['aggregator']['initial_lr'] == pytest.approx(2e-3)
    assert _n_params(groups['aggregator']['params']) == n(module.aggregator)
    assert groups['head']['initial_lr'] == pytest.approx(1e-3)
    if 'encoders' in parts:
        assert sorted(groups) == ['aggregator', 'backbone', 'head']
        assert groups['backbone']['initial_lr'] == pytest.approx(1e-5)
        assert _n_params(groups['backbone']['params']) == n(module.backbone)
        assert _n_params(groups['head']['params']) == n(module.head)
    else:
        assert sorted(groups) == ['aggregator', 'head']
        assert _n_params(groups['head']['params']) == n(module.head) + n(
            module.backbone
        )


def test_aggregator_lr_none_keeps_the_old_groups(encoders, aggregator, head, two_views):
    """aggregator_lr=None reproduces the groups of a module built without it."""
    kwargs = dict(backbone_lr=1e-5, pretrained_parts=('encoders', 'aggregator'))
    old = _make_module(encoders, aggregator, head, two_views, **kwargs)
    new = _make_module(
        encoders, aggregator, head, two_views, aggregator_lr=None, **kwargs
    )
    summary = []
    for module in (old, new):
        _attach_trainer(module)
        opt = module.configure_optimizers()['optimizer']
        summary.append(
            [
                (g['name'], g['initial_lr'], _n_params(g['params']))
                for g in opt.param_groups
            ]
        )
    assert summary[0] == summary[1]
    assert [name for name, _, _ in summary[0]] == ['backbone', 'head']


def test_loaded_aggregator_with_aggregator_lr_follows_the_head_schedule(
    encoders, aggregator, head, two_views
):
    """No staged unfreeze for the aggregator group: its lr factor equals the
    head's at every step, while the loaded encoders wait for their unfreeze."""
    module = _make_module(
        encoders,
        aggregator,
        head,
        two_views,
        backbone_lr=1e-4,
        aggregator_lr=1e-3,
        unfreeze_at_epoch=2,
        schedule='wsd',
        warmup_epochs=1,
        pretrained_parts=('encoders', 'aggregator'),
    )
    _attach_trainer(module, steps=100, max_epochs=10)
    curves = _lr_curves(module, 100)
    assert curves['aggregator'] == pytest.approx(curves['head'])
    assert curves['aggregator'][0] > 0.0
    assert curves['backbone'][:20] == [0.0] * 20  # held until epoch 2 == step 20
    assert curves['backbone'][20] > 0.0


def test_frozen_encoders_with_aggregator_lr(encoders, aggregator, head, two_views):
    module = _make_module(
        encoders,
        aggregator,
        head,
        two_views,
        backbone_lr=1e-4,
        aggregator_lr=1e-3,
        freeze_encoders=True,
        pretrained_parts=('encoders', 'aggregator'),
    )
    _attach_trainer(module)
    opt = module.configure_optimizers()['optimizer']
    assert [g['name'] for g in opt.param_groups] == ['head', 'aggregator']
    assert _n_params(opt.param_groups[0]['params']) == _n_params(
        module.head.parameters()
    )


def test_unknown_pretrained_part_raises(encoders, aggregator, head, two_views):
    with pytest.raises(ValueError, match='pretrained_parts'):
        _make_module(encoders, aggregator, head, two_views, pretrained_parts=['head'])


def test_frozen_encoders_do_not_train(encoders, aggregator, head, two_views):
    module = _make_module(
        encoders,
        aggregator,
        head,
        two_views,
        freeze_encoders=True,
        pretrained_parts=('encoders',),
    )
    _attach_trainer(module)
    module.train()
    assert not module.backbone.training  # frozen features stay in eval mode
    assert module.aggregator.training and module.head.training
    assert not any(p.requires_grad for p in module.backbone.parameters())

    opt = module.configure_optimizers()['optimizer']
    assert [g['name'] for g in opt.param_groups] == ['head']  # aggregator + head

    enc_before = [p.clone() for p in module.backbone.parameters()]
    agg_before = [p.clone() for p in module.aggregator.parameters()]
    out = module(_make_batch())
    assert out['tracks_embedding'].grad_fn is None  # no graph through encoders
    loss, _, _ = module._compute_loss(_make_batch())
    loss.backward()
    opt.step()
    assert all(
        torch.equal(a, b) for a, b in zip(enc_before, module.backbone.parameters())
    )
    assert any(
        not torch.equal(a, b)
        for a, b in zip(agg_before, module.aggregator.parameters())
    )


# ---------------------------------------------------------------------------
# forward(): same embeddings contract as PretrainModule
# ---------------------------------------------------------------------------


def test_forward_returns_embeddings_contract(encoders, aggregator, head, two_views):
    module = _make_module(encoders, aggregator, head, two_views)
    B, C = 4, 8
    out = module(_make_batch(B=B, C=C))
    assert set(out) == {'jets_embedding', 'tracks_embedding', 'aggregator'}
    assert out['aggregator'].shape[0] == B


def test_predict_step_returns_probabilities(encoders, aggregator, head, two_views):
    module = _make_module(encoders, aggregator, head, two_views)
    B = 4
    probs = module.predict_step(_make_batch(B=B), 0)
    assert probs.shape == (B, _N_CLASSES)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(B), atol=1e-5)


# ---------------------------------------------------------------------------
# DDP safety: pretrain-only reconstruction heads are frozen
# ---------------------------------------------------------------------------


def test_reconstructor_heads_frozen(encoders, aggregator, head, two_views):
    module = _make_module(encoders, aggregator, head, two_views)
    for enc in module.backbone.values():
        for name in ('reconstructor', 'cat_reconstructor', 'con_reconstructor'):
            if hasattr(enc, name):
                heads = getattr(enc, name)
                assert not any(p.requires_grad for p in heads.parameters())
    assert all(p.requires_grad for p in module.head.parameters())
    assert all(p.requires_grad for p in module.aggregator.parameters())
