"""Tests for the training plumbing in experiments/train.py (audit Group C).

Covers:
  * strict, typed CLI parsing (unknown flags are errors; bools are not
    ``bool("false") == True``),
  * the held-out TWO-VIEW eval loader (the "single-view eval" P0),
  * train/eval normalization agreement,
  * config fields that were previously inert actually reaching the losses
    (sigma_mode, cir_residual_mode, resid_cov method, train_subset),
  * the LR warmup schedule (previously an inert config field),
  * a 1-epoch end-to-end run that writes metrics.json["final"].
"""

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.configs import get_config, CONFIG_REGISTRY
from experiments.train import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    NormalizedViewDataset,
    _build_scheduler,
    build_contrastive_transform,
    build_dataloaders,
    build_eval_contrastive_loader,
    build_eval_transform,
    build_model_and_loss,
    parse_cli,
    resolve_hsic_sigma,
)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_typed_overrides():
    cfg = parse_cli([
        "--config", "config_cir_cmnist",
        "--epochs", "7",
        "--hsic_lambda", "0.2",
        "--amp", "false",
        "--train_subset", "100",
        "--scm_causal_parents", "[2, 3]",
        "--plateau_early_stop", "true",
    ])
    assert cfg.epochs == 7 and isinstance(cfg.epochs, int)
    assert cfg.hsic_lambda == pytest.approx(0.2)
    assert cfg.amp is False, "bool override must parse 'false' as False"
    assert cfg.train_subset == 100
    assert cfg.scm_causal_parents == [2, 3]
    assert cfg.plateau_early_stop is True
    # Unrelated fields keep their registry defaults.
    assert cfg.temperature == pytest.approx(0.1)


def test_cli_rejects_unknown_flag():
    """A typo must be an error, not a silently ignored override."""
    with pytest.raises(SystemExit):
        parse_cli(["--config", "config_cir_cmnist", "--epcoh", "5"])


def test_cli_rejects_bad_bool():
    with pytest.raises(SystemExit):
        parse_cli(["--config", "config_cir_cmnist", "--amp", "maybe"])


def test_cli_registry_choices():
    for name in CONFIG_REGISTRY:
        assert parse_cli(["--config", name]).dataset == get_config(name).dataset


def test_metadata_records_unknown_when_git_status_times_out(monkeypatch):
    import subprocess
    from types import SimpleNamespace
    from experiments import train

    def fake_run(args, **kwargs):
        if args[1] == "status":
            raise subprocess.TimeoutExpired(args, 5)
        return SimpleNamespace(returncode=0, stdout="abc123\n")

    monkeypatch.setattr(train.subprocess, "run", fake_run)
    metadata = train._collect_repro_meta(get_config("config_cir_scm_a"))
    assert metadata["git_commit"] == "abc123"
    assert metadata["git_dirty"] is None


# ---------------------------------------------------------------------------
# Dataloaders / eval
# ---------------------------------------------------------------------------

def _tiny_scm_config(**overrides):
    cfg = get_config("config_cir_scm_a")
    cfg.device = "cpu"
    cfg.num_workers = 0
    cfg.scm_train_size = 16
    cfg.scm_val_size = 8
    cfg.batch_size = 4
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def test_build_dataloaders_returns_six_including_two_view_eval():
    """Regression: there was NO held-out two-view loader (single-view eval P0)."""
    cfg = _tiny_scm_config()
    scm, train, probe, corr, uncorr, eval_loader = build_dataloaders(cfg)
    assert scm is not None
    for loader in (train, probe, corr, uncorr, eval_loader):
        assert len(loader) > 0

    x1, x2, y, s = next(iter(eval_loader))
    assert x1.shape == x2.shape == (4, 3, 32, 32)
    assert not torch.equal(x1, x2), (
        "eval views are identical — the validation loss would ignore CIR"
    )
    assert set(y.unique().tolist()) <= {0, 1}


def test_scm_train_split_is_seeded_and_reproducible():
    cfg = _tiny_scm_config()
    _, tr_a, *_ = build_dataloaders(cfg)
    _, tr_b, *_ = build_dataloaders(cfg)
    xa, ya, _, _ = next(iter(tr_a))
    xb, yb, _, _ = next(iter(tr_b))
    assert torch.equal(xa, xb) and torch.equal(ya, yb)


def test_train_subset_sizes_the_train_loader():
    cfg = _tiny_scm_config(train_subset=8, batch_size=4)
    _, train, *_ = build_dataloaders(cfg)
    # drop_last=True => floor(8 / 4) = 2 batches
    assert len(train) == 2


def test_eval_transform_matches_train_normalization():
    """Train normalized with ImageNet stats while eval did not (audit C)."""
    train_tf = build_contrastive_transform("colored_mnist")
    eval_tf = build_eval_transform("colored_mnist")
    train_norm = [t for t in train_tf.transforms if t.__class__.__name__ == "Normalize"]
    eval_norm = [t for t in eval_tf.transforms if t.__class__.__name__ == "Normalize"]
    assert len(train_norm) == 1 and len(eval_norm) == 1
    assert list(train_norm[0].mean) == IMAGENET_MEAN
    assert list(eval_norm[0].mean) == IMAGENET_MEAN
    assert list(train_norm[0].std) == IMAGENET_STD
    assert list(eval_norm[0].std) == IMAGENET_STD


def test_aug_strength_strong_color_builds_a_different_pipeline():
    default = build_contrastive_transform("colored_mnist", aug_strength="default")
    strong = build_contrastive_transform("colored_mnist", aug_strength="strong_color")
    assert len(strong.transforms) > len(default.transforms)
    with pytest.raises(ValueError):
        build_contrastive_transform("colored_mnist", aug_strength="banana")


class _TinyBase(torch.utils.data.Dataset):
    def __len__(self):
        return 6

    def __getitem__(self, idx):
        return torch.full((3, 8, 8), float(idx)), idx % 2, 0


def test_normalized_view_dataset_applies_transform_once():
    ds = NormalizedViewDataset(_TinyBase(), build_eval_transform("colored_mnist"))
    x, y, s = ds[0]
    assert x.shape == (3, 8, 8)
    assert x.mean().item() != 0.0  # normalization actually ran


def test_build_eval_contrastive_loader_yields_two_views():
    tf = build_contrastive_transform("colored_mnist")
    loader = build_eval_contrastive_loader(_TinyBase(), tf, batch_size=4, seed=3)
    x1, x2, y, s = next(iter(loader))
    assert x1.shape == x2.shape == (4, 3, 32, 32)
    # Seeded: the same seed draws the same validation views.
    loader2 = build_eval_contrastive_loader(_TinyBase(), tf, batch_size=4, seed=3)
    y1a, y2a, _, _ = next(iter(loader2))
    assert torch.equal(x1, y1a) and torch.equal(x2, y2a)


# ---------------------------------------------------------------------------
# Loss wiring (previously inert config fields)
# ---------------------------------------------------------------------------

def test_resolve_hsic_sigma_modes():
    cfg = get_config("config_cir_cmnist")
    cfg.sigma_mode = "per_column_median"
    assert resolve_hsic_sigma(cfg) is None
    cfg.sigma_mode = "fixed"
    cfg.hsic_sigma = 2.5
    assert resolve_hsic_sigma(cfg) == pytest.approx(2.5)
    cfg.hsic_sigma = None
    with pytest.raises(ValueError):
        resolve_hsic_sigma(cfg)
    cfg.sigma_mode = "nonsense"
    with pytest.raises(ValueError):
        resolve_hsic_sigma(cfg)


def test_cir_config_reaches_the_regularizer():
    cfg = get_config("config_cir_cmnist")
    cfg.sigma_mode = "fixed"
    cfg.hsic_sigma = 1.5
    cfg.cir_residual_mode = "single"
    _, loss_fn = build_model_and_loss(cfg, torch.device("cpu"))
    reg = loss_fn.regularizer
    assert reg.residual_mode == "single"
    assert reg._hsic_fn.sigma == pytest.approx(1.5)


def test_resid_cov_method_is_buildable_and_grads_flow():
    cfg = get_config("config_resid_cov_cmnist")
    encoder, loss_fn = build_model_and_loss(cfg, torch.device("cpu"))
    from baselines.resid_cov import ResidCov
    assert isinstance(loss_fn, ResidCov)
    x = torch.randn(4, 3, 32, 32, requires_grad=False)
    h1, z1 = encoder(x)
    h2, z2 = encoder(x + 0.01)
    loss, metrics = loss_fn(z1, z2, h1, h2)
    assert torch.isfinite(loss)
    assert {"contrastive_loss", "resid_cov_loss", "total_loss"} <= set(metrics)
    loss.backward()
    grads = [p.grad for p in encoder.parameters() if p.grad is not None]
    assert grads and sum(g.abs().sum() for g in grads) > 0


# ---------------------------------------------------------------------------
# LR schedule
# ---------------------------------------------------------------------------

def _lrs(schedule_cfg, steps_per_epoch, n_steps):
    opt = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=1e-3)
    sch = _build_scheduler(schedule_cfg, opt, steps_per_epoch)
    out = [sch.get_last_lr()[0]]
    for _ in range(n_steps):
        sch.step()
        out.append(sch.get_last_lr()[0])
    return out


def test_warmup_ramps_linearly_then_cosine_decays():
    cfg = get_config("config_cir_cmnist")
    cfg.lr_warmup_epochs = 2
    cfg.epochs = 10
    steps_per_epoch = 5
    lrs = _lrs(cfg, steps_per_epoch, n_steps=2 * steps_per_epoch + 10)
    assert lrs[0] == pytest.approx(1e-3 / (2 * steps_per_epoch), rel=1e-6)
    assert lrs[2 * steps_per_epoch] == pytest.approx(1e-3, rel=1e-6)
    assert lrs[-1] < lrs[2 * steps_per_epoch], "cosine must decay after warmup"


def test_warmup_zero_matches_cosine_annealing_lr():
    """The rewrite must not change the default schedule."""
    cfg = get_config("config_cir_cmnist")
    cfg.lr_warmup_epochs = 0
    cfg.epochs = 4
    steps_per_epoch = 10
    total = cfg.epochs * steps_per_epoch

    mine = _lrs(cfg, steps_per_epoch, n_steps=total)

    opt = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=1e-3)
    ref = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)
    theirs = [ref.get_last_lr()[0]]
    for _ in range(total):
        ref.step()
        theirs.append(ref.get_last_lr()[0])

    assert mine == pytest.approx(theirs, rel=1e-9)


# ---------------------------------------------------------------------------
# End-to-end smoke (fast, CPU, no dataset download)
# ---------------------------------------------------------------------------

def test_one_epoch_run_writes_final_metrics(tmp_path):
    from experiments.train import main

    cfg = get_config("config_cir_scm_a")
    cfg.device = "cpu"
    cfg.backbone = "small_cnn"
    cfg.proj_hidden_dim = 32
    cfg.proj_out_dim = 16
    cfg.rff_dim = 16
    cfg.num_workers = 0
    cfg.epochs = 1
    cfg.eval_every = 1
    cfg.ckpt_every = 1
    cfg.scm_train_size = 8
    cfg.scm_val_size = 4
    cfg.batch_size = 4
    cfg.acs_n_samples = 4
    cfg.output_dir = str(tmp_path)
    cfg.run_name = "smoke_c"
    cfg.amp = False
    main(cfg)

    metrics = json.loads((tmp_path / "smoke_c" / "metrics.json").read_text())
    assert metrics["epochs_run"] == 1
    assert "final" in metrics, "metrics.json must carry the reported (final) block"
    assert metrics["final"]["eval_loss"] >= 0
    assert metrics["final"]["acs"]["concentration"] >= 0
    assert (tmp_path / "smoke_c" / "config.json").exists()
    assert (tmp_path / "smoke_c" / "metadata.json").exists()
    # A completed rerun must not replace the final metrics. If a session died
    # after the last checkpoint but before finalization, it must finalize it.
    metrics_path = tmp_path / "smoke_c" / "metrics.json"
    original = metrics_path.read_bytes()
    cfg.resume = True
    main(cfg)
    assert metrics_path.read_bytes() == original
    metrics_path.unlink()
    config_path = tmp_path / "smoke_c" / "config.json"
    saved_config = config_path.read_bytes()
    old_lr = cfg.lr
    cfg.lr *= 2
    with pytest.raises(ValueError, match="configuration"):
        main(cfg)
    assert config_path.read_bytes() == saved_config
    cfg.lr = old_lr
    main(cfg)
    recovered = json.loads(metrics_path.read_text())
    assert recovered["completed"] and recovered["epochs_run"] == 1
    assert "acs_nuisance" in recovered["final"]
