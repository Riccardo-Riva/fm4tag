"""Public ``run()`` entry point: build everything from config and drive Lightning.

This is the framework-agnostic workflow used by both the Hydra CLI
(:mod:`fm4tag.cli.engine`) and notebooks/scripts.  Runtime objects (encoders,
aggregator, views, datamodule) are built here and injected into the
Hydra-instantiated modules as kwarg overrides — the modules themselves never
see the config.  ``_convert_='all'`` is passed at the call sites so plain
dicts/lists cross the constructor boundary and ``save_hyperparameters`` keeps
checkpoints ``weights_only``-loadable.
"""

from __future__ import annotations

import os
import warnings

import torch
import yaml
from hydra.utils import instantiate as hydra_instantiate
from omegaconf import DictConfig, OmegaConf

import lightning as L

from fm4tag.utils import (
    build_aggregator,
    build_encoders,
    build_head,
    instantiate_callbacks,
    instantiate_loggers,
    checkpoint_trained_aggregator,
    load_pretrained_aggregator,
    load_pretrained_encoders,
)


def class_weights_from_config(cfg: DictConfig) -> list[float]:
    """Per-class CE weights of the global object's label, from ``class_dict_path``.

    The same class-dict file the datamodule uses; read when
    ``use_class_weights`` is true.  Checked here, at startup, so a wrong file
    fails before any data is loaded.

    Args:
        cfg: Composed config with ``class_dict_path``, ``global_object`` and
            ``variables.<global_object>.label`` / ``.unique_labels``.

    Returns:
        One weight per class, in the file's order.

    Raises:
        ValueError: ``class_dict_path`` is not set, the file has no weights
            for the global object's label, or their number is not the number
            of classes.
        FileNotFoundError: ``class_dict_path`` does not exist.
    """
    hint = 'set class_dict_path to a class dict, or use_class_weights=false'
    path = cfg.get('class_dict_path')
    if path is None:
        raise ValueError(f'use_class_weights=true needs class_dict_path: {hint}')
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"use_class_weights=true, but class_dict_path '{path}' does not exist: {hint}"
        )
    with open(path) as f:
        class_dict = yaml.safe_load(f) or {}
    obj = cfg.global_object
    label_var = cfg.variables[obj].label
    entry = class_dict.get(obj)
    if not isinstance(entry, dict) or label_var not in entry:
        found = (
            f'top-level keys {sorted(class_dict)}'
            if not isinstance(entry, dict)
            else f'{obj} keys {sorted(entry)}'
        )
        raise ValueError(
            f"'{path}' has no class weights for {obj}.{label_var} "
            f'(found {found}): {hint}'
        )
    weights = list(entry[label_var])
    n_classes = len(cfg.variables[obj].unique_labels)
    if len(weights) != n_classes:
        raise ValueError(
            f"'{path}': {len(weights)} class weights for {obj}.{label_var}, but "
            f'{n_classes} classes {list(cfg.variables[obj].unique_labels)}: {hint}'
        )
    return weights


def _load_aggregator(mode: str | bool, ckpt_path: str) -> bool:
    """``load_aggregator``: ``auto`` loads it only if pretraining trained it."""
    trained = checkpoint_trained_aggregator(ckpt_path)
    if mode == 'auto':
        if trained is None:
            warnings.warn(
                f"load_aggregator=auto: '{ckpt_path}' does not record "
                'jet_contrastive; loading the aggregator anyway.',
                stacklevel=2,
            )
        return trained is not False
    if mode is True and trained is False:
        warnings.warn(
            f"load_aggregator=true, but '{ckpt_path}' was pretrained with "
            'jet_contrastive=0: its aggregator is the random init.',
            stacklevel=2,
        )
    if mode not in (True, False):
        raise ValueError(f'load_aggregator must be auto, true or false, got {mode!r}')
    return mode


def _check_chunk_size(chunk_size: int | None, batch_size: int) -> None:
    """Training batches must split into whole jet chunks (eval may be ragged)."""
    if chunk_size is None:
        return
    if chunk_size < 1 or batch_size % chunk_size:
        raise ValueError(
            f'datamodule.batch_size={batch_size} must be a positive multiple of '
            f'chunk_size={chunk_size}.'
        )


def run(
    cfg: DictConfig,
    *,
    phase: str | None = None,
    action: str | None = None,
    encoder_ckpt: str | None = None,
    ckpt_path: str | None = None,
    extra_callbacks: list | None = None,
) -> L.Trainer:
    """Run the training / evaluation / prediction workflow.

    Returns the :class:`~lightning.Trainer` (e.g. for
    ``trainer.checkpoint_callback.best_model_path`` or
    ``trainer.callback_metrics``).

    Args:
        cfg:          Fully resolved OmegaConf DictConfig (from a YAML config
                      file).  ``phase``, ``action``, ``encoder_ckpt``, and
                      ``ckpt_path`` inside the config are used as defaults and
                      can be overridden by the keyword arguments below.
        phase:        ``"pretrain"`` or ``"finetune"``.  Overrides
                      ``cfg.phase`` when provided.
        action:       ``"fit"``, ``"test"``, or ``"predict"``.  Overrides
                      ``cfg.action`` when provided.
        encoder_ckpt: Path to a pretraining checkpoint to load encoder weights
                      from (finetune only).  Overrides ``cfg.encoder_ckpt``.
        ckpt_path:    Lightning checkpoint path for resuming ``fit``, or for
                      ``test`` / ``predict``.  Overrides ``cfg.ckpt_path``.
        extra_callbacks: Additional Lightning callbacks appended after the
                      ones built from config.  Used by the HPO module to
                      inject :class:`~fm4tag.hpo._OptunaMetricCallback`.
    """
    _phase = phase or cfg.get('phase', 'finetune')
    _action = action or cfg.get('action', 'fit')
    _enc_ckpt = encoder_ckpt or cfg.get('encoder_ckpt')
    _ckpt = ckpt_path or cfg.get('ckpt_path')

    if _phase not in ('pretrain', 'finetune'):
        raise ValueError(f"phase must be 'pretrain' or 'finetune', got {_phase!r}")
    if cfg.get('require_encoder_ckpt', False) and _enc_ckpt is None:
        raise ValueError(
            'require_encoder_ckpt is set (a pretrained arm) but no encoder_ckpt '
            'was given; refusing to train from random init.'
        )

    torch.set_float32_matmul_precision(cfg.get('float32_matmul_precision', 'high'))
    L.seed_everything(cfg.get('seed', 42), workers=True)

    # ── Trainer infrastructure ────────────────────────────────────────────
    logger = instantiate_loggers(cfg.get('logger'))
    # Shared callbacks + phase-specific extras, merged in (not appended) so
    # that reusing a shared callback's key (e.g. ``model_checkpoint``) patches
    # its fields — such as ``monitor`` — instead of instantiating a second,
    # competing callback. Genuinely new keys (e.g. BackboneFinetuning, which
    # requires ``module.backbone`` and must not be built during pretraining)
    # are still added as normal.
    callbacks_cfg = cfg.get('callbacks')
    if _phase == 'finetune' and cfg.get('callbacks_finetune'):
        callbacks_cfg = OmegaConf.merge(callbacks_cfg, cfg.callbacks_finetune)
    callbacks = instantiate_callbacks(callbacks_cfg)
    if extra_callbacks:
        callbacks.extend(extra_callbacks)

    profiler = hydra_instantiate(cfg.profiler) if cfg.get('profiler') else None

    trainer_kwargs = OmegaConf.to_container(cfg.trainer, resolve=True)
    trainer = L.Trainer(
        callbacks=callbacks,
        logger=logger,
        profiler=profiler,
        **trainer_kwargs,
    )

    # ── Data ──────────────────────────────────────────────────────────────
    _check_chunk_size(cfg.get('chunk_size'), cfg.datamodule.batch_size)
    dm = hydra_instantiate(
        cfg.datamodule,
        _convert_='all',
        train_dataset_path=(
            cfg.pretrain_dataset_path
            if _phase == 'pretrain'
            else cfg.train_dataset_path
        ),
    )

    # ── Models + module ───────────────────────────────────────────────────
    encoders = build_encoders(cfg)
    aggregator = build_aggregator(cfg, encoders)
    views = [hydra_instantiate(v) for v in cfg.get('views', [])]
    # Optimiser + lr schedule: written once in the config, shared by both modules.
    optimizer_kwargs = OmegaConf.to_container(cfg.optimizer, resolve=True)

    if _phase == 'pretrain':
        module: L.LightningModule = hydra_instantiate(
            cfg.pretrain,
            encoders=encoders,
            aggregator=aggregator,
            views=views,
            _convert_='all',
            **optimizer_kwargs,
        )

    else:  # finetune
        head = build_head(cfg, aggregator)

        # Which parts start from pretrained weights: they get backbone_lr and
        # the staged unfreeze; everything else trains at the head's lr.
        pretrained_parts: list[str] = []
        if _enc_ckpt is not None:
            if load_pretrained_encoders(encoders, _enc_ckpt):
                pretrained_parts.append('encoders')
            if _load_aggregator(cfg.get('load_aggregator', 'auto'), _enc_ckpt):
                if load_pretrained_aggregator(aggregator, _enc_ckpt):
                    pretrained_parts.append('aggregator')

        overrides: dict = {'pretrained_parts': pretrained_parts}
        if cfg.get('use_class_weights', False):
            overrides['class_weights'] = class_weights_from_config(cfg)

        n_classes = len(cfg.variables[cfg.global_object].unique_labels)
        module = hydra_instantiate(
            cfg.finetune,
            encoders=encoders,
            aggregator=aggregator,
            head=head,
            views=views,
            n_classes=n_classes,
            _convert_='all',
            **optimizer_kwargs,
            **overrides,
        )

    # ── Action ────────────────────────────────────────────────────────────
    # Checkpoints written by the current modules contain only plain-typed
    # hyper-parameters and load under torch's weights_only=True default.
    # Pre-refactor checkpoints (omegaconf objects in hyper_parameters) need
    # an explicit weights_only=False here.
    if _action == 'fit':
        trainer.fit(module, dm, ckpt_path=_ckpt)

    elif _action == 'test':
        trainer.test(module, dm, ckpt_path=_ckpt or 'best')

    elif _action == 'predict':
        predictions = trainer.predict(module, dm, ckpt_path=_ckpt or 'best')
        out_dir = trainer.log_dir or cfg.get('output_dir', 'outputs')
        os.makedirs(out_dir, exist_ok=True)
        torch.save(predictions, os.path.join(out_dir, 'predictions.pt'))

    else:
        raise ValueError(f"action must be 'fit', 'test', or 'predict', got {_action!r}")

    return trainer
