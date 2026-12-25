"""Main training loop.

Usage:
    python experiments/train.py --config config_cir_cmnist
    python experiments/train.py --config config_simclr_cmnist
    python experiments/train.py --config config_cir_cmnist --hsic_lambda 0.5 --epochs 100
"""

import os
import csv
import sys
import json
import math
import time
import random
import argparse
import subprocess
from pathlib import Path
from datetime import datetime, timezone
from dataclasses import asdict, fields

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms as T
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.configs import TrainConfig, get_config, CONFIG_REGISTRY
from data.synthetic_scm import get_scm
from data.colored_mnist import ColoredMNIST
from data.waterbirds import WaterbirdsWrapper
from models.encoder import Encoder
from losses.ntxent import NTXentLoss
from losses.cir import CIRLoss
from baselines.simclr import SimCLR
from baselines.simclr_marginal import SimCLRMarginalHSIC
from baselines.barlow_twins import BarlowTwins
from baselines.vicreg import VICReg
from baselines.circe import CIRCE
from baselines.resid_cov import ResidCov
from diagnostics.acs import average_causal_sensitivity
from diagnostics.itg import invariance_to_spurious_correlation

# Input normalization shared by EVERY pipeline stage (train augmentation,
# two-view eval, single-view ITG eval). Previously train normalized with
# ImageNet stats while the eval loaders did not — see build_eval_transform.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed: int, deterministic: bool = True):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass


def _git_commit_hash() -> str:
    """Return the current git commit hash, or 'unknown' if unavailable."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, cwd=Path(__file__).resolve().parent.parent,
            timeout=5,
        )
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _collect_repro_meta(cfg) -> dict:
    """Collect reproducibility metadata for results logging."""
    try:
        import torchvision
        torchvision_version = torchvision.__version__
    except Exception:
        torchvision_version = None
    try:
        import wilds
        wilds_version = wilds.__version__
    except Exception:
        wilds_version = None
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=normal"],
            cwd=Path(__file__).resolve().parent.parent, capture_output=True,
            text=True, timeout=5,
        )
        dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        # Unknown is distinct from clean: do not lose a run or misreport its
        # provenance when the filesystem or Git is temporarily unavailable.
        dirty = None
    return {
        "git_commit": _git_commit_hash(),
        "git_dirty": dirty,
        "torch_version": torch.__version__,
        "torch_cuda_available": torch.cuda.is_available(),
        "torch_cuda_version": torch.version.cuda if torch.version.cuda else None,
        "cuda_device_name": (torch.cuda.get_device_name(0)
                             if torch.cuda.is_available() else None),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "torchvision": torchvision_version,
        "wilds": wilds_version,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": asdict(cfg),
    }


def resolve_ckpt_dir(cfg: TrainConfig, output_dir: Path) -> Path:
    """Return the directory where checkpoints are written.

    Uses cfg.ckpt_root/{run_name} (Google Drive on Colab) when cfg.ckpt_root
    is set and we are on a POSIX host; otherwise falls back to
    {output_dir}/checkpoints (e.g. local Windows dev).
    """
    default_root = "/content/drive/MyDrive/causal-cir-checkpoints"
    if cfg.ckpt_root and (cfg.ckpt_root != default_root or Path("/content/drive").exists()):
        return Path(cfg.ckpt_root) / cfg.run_name
    return output_dir / "checkpoints"


def find_latest_ckpt(cfg: TrainConfig, output_dir: Path):
    """Return the latest.pt path for this run, or None if it doesn't exist."""
    ckpt_dir = resolve_ckpt_dir(cfg, output_dir)
    latest = ckpt_dir / "latest.pt"
    return latest if latest.exists() else None


# ---------------------------------------------------------------------------
# Contrastive dataset wrapper: applies augmentation twice per sample
# ---------------------------------------------------------------------------

class ContrastiveDataset(Dataset):
    """Wraps a base dataset to produce two augmented views per sample.

    The base dataset should return (img, label, spurious_label) where img
    is a PIL image or preprocessed tensor. The transform is applied
    independently to generate two views.
    """

    def __init__(self, base_dataset, transform):
        self.base = base_dataset
        self.transform = transform

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img, label, spurious = self.base[idx]
        x1 = self.transform(img)
        x2 = self.transform(img)
        return x1, x2, label, spurious


def build_contrastive_transform(dataset_name: str, resolution: int = 224,
                                aug_strength: str = "default"):
    """Build the STOCHASTIC augmentation pipeline used for contrastive views.

    For Colored MNIST: the dataset returns (3,32,32) tinted tensors in [0,1],
    so we add crop/flip/color jitter and then ImageNet normalization (the
    same constants as ``build_eval_transform`` — train and eval must agree).

    ``aug_strength``: "default" (crop + ColorJitter(0.4,0.4,0.4,0.1)) or
    "strong_color" (ColorJitter(0.8,0.8,0.8,0.2) + RandomGrayscale(0.2)),
    used by the strong-augmentation ablation config.

    For Waterbirds: ImageNet-style crop+flip at `resolution` px, applied to
    the RAW PIL image the wrapper returns when ``augment=None``.

    Returns a transform, or None if the dataset needs raw PIL.
    """
    if dataset_name == "colored_mnist":
        if aug_strength == "default":
            color = [T.ColorJitter(0.4, 0.4, 0.4, 0.1)]
        elif aug_strength == "strong_color":
            color = [T.ColorJitter(0.8, 0.8, 0.8, 0.2), T.RandomGrayscale(p=0.2)]
        else:
            raise ValueError(
                f"Unknown aug_strength '{aug_strength}'. "
                "Choose 'default' or 'strong_color'."
            )
        # ColoredMNIST already returns tensors — we add on-the-fly augmentation
        return T.Compose([
            T.RandomResizedCrop(32, scale=(0.2, 1.0)),
            *color,
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    elif dataset_name == "waterbirds":
        aug = T.Compose([
            T.RandomResizedCrop(resolution, scale=(0.7, 1.0)),
            T.RandomHorizontalFlip(p=0.5),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
        return aug
    return None


def build_eval_transform(dataset_name: str, resolution: int = 224):
    """Deterministic preprocessing for every SINGLE-VIEW eval loader.

    Audit fix: the ITG probe / correlated / uncorrelated loaders previously
    consumed raw dataset output, i.e. Colored MNIST images in [0,1] with NO
    normalization, while training fed ImageNet-normalized images to the same
    encoder. The probe therefore read a different input distribution than the
    one the encoder was trained on and its accuracy meant nothing.

    Waterbirds needs no extra work: ``WaterbirdsWrapper(augment=False)``
    already applies resize + center-crop + the SAME ImageNet normalization.
    """
    if dataset_name == "colored_mnist":
        # The dataset already yields (3,32,32) float tensors in [0,1].
        return T.Compose([T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)])
    if dataset_name == "waterbirds":
        return None  # handled inside WaterbirdsWrapper(augment=False)
    return None


class NormalizedViewDataset(Dataset):
    """Apply ``transform`` to the image of a (img, label, spurious) dataset.

    Used so single-view eval loaders run through ``build_eval_transform``
    (normalization) without disturbing the base dataset object that the
    contrastive wrapper also uses.
    """

    def __init__(self, base_dataset, transform):
        self.base = base_dataset
        self.transform = transform

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img, label, spurious = self.base[idx]
        if self.transform is not None:
            img = self.transform(img)
        return img, label, spurious


class FixedAugmentationDataset(Dataset):
    """Seed augmentation per index without changing the caller's RNG."""
    def __init__(self, dataset, seed):
        self.dataset, self.seed = dataset, seed

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed + idx)
            return self.dataset[idx]


def build_eval_contrastive_loader(base_dataset, transform, batch_size: int,
                                  num_workers: int = 0, seed: int = 0):
    """Held-out TWO-VIEW loader used for model selection and early stopping.

    Audit fix ("single-view eval"): the validation loss used to pick best.pt
    and to trigger plateau early stopping was computed by feeding the SAME
    image twice (``x1 = x2 = x``), which measures a different objective from
    the training loss — in particular the CIR penalty collapses to 0 on it,
    so CIR runs were selected by a criterion that ignores the regularizer.

    Here each validation sample is augmented twice independently through the
    training pipeline, so the validation loss is the same quantity that is
    minimized on the train split. It is stochastic by construction; the
    loader's generator is seeded so the draw is identical across runs and
    across methods being compared.
    """
    dataset = FixedAugmentationDataset(ContrastiveDataset(base_dataset, transform=transform), seed)
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        generator=gen,
        worker_init_fn=_seed_worker,
    )


class SCMDataset(Dataset):
    """Two-view synthetic SCM dataset with pre-generated, seeded latents.

    Fixes the audit's identical-views P0: every sample is rendered from a
    PAIR ``(z1, z2)`` drawn by ``scm.sample_pair`` — the causal parents S are
    shared across the two views while every other latent is resampled, so the
    views are genuinely different (this is Assumption 1 of the paper).

    Latents are pre-generated once at construction from a seeded CPU
    generator, so the dataset is deterministic: same ``(seed, size)`` =>
    same latents, independent of the global RNG, DataLoader worker seeding,
    or epoch. Only the (cheap, differentiable-frozen) rendering happens in
    ``__getitem__``, which keeps the 20k-sample training split from holding
    ~0.5 GB of images in RAM.

    Returns ``(x1, x2, y, s)``:
      * ``x1, x2``: the two rendered views, shape (3, H, W) in [0, 1]
      * ``y``: ``1[sum_{i in S} z1_i > 0]`` — the causal label. S is shared
        across views, so ``y`` is identical for both views of a sample.
      * ``s``: the spurious attribute, a documented all-zero placeholder
        (synthetic SCM data has no spurious attribute by construction).
    """

    def __init__(self, scm, size=5000, seed=0):
        self.scm = scm
        self.size = int(size)
        self.noise_seed = int(seed)
        gen = torch.Generator().manual_seed(int(seed))
        with torch.no_grad():
            z1, z2 = scm.sample_pair(self.size, generator=gen)
        self.z1 = z1.float().cpu()
        self.z2 = z2.float().cpu()

        causal = list(scm.get_causal_latent_indices())
        if causal:
            self.y = (self.z1[:, causal].sum(dim=1) > 0).long()
        else:
            self.y = torch.zeros(self.size, dtype=torch.long)
        self.s = torch.zeros(self.size, dtype=torch.long)

        # S is shared across views => the label must agree with z2 as well.
        if causal:
            y2 = (self.z2[:, causal].sum(dim=1) > 0).long()
            assert torch.equal(self.y, y2), (
                "sample_pair did not preserve the causal parents S across views"
            )

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        with torch.no_grad():
            gen = torch.Generator().manual_seed(self.noise_seed + idx * 2)
            x1 = self.scm.render(self.z1[idx:idx + 1], generator=gen).squeeze(0)  # (3, H, W)
            x2 = self.scm.render(self.z2[idx:idx + 1], generator=gen).squeeze(0)
        return x1, x2, int(self.y[idx]), int(self.s[idx])


def _loader_generator(seed: int) -> torch.Generator:
    """A seeded CPU generator: DataLoader shuffling/augmentation draw order."""
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return gen


def _seed_worker(worker_id: int):
    """Give every DataLoader worker its own RNG stream.

    Workers started with num_workers > 0 otherwise inherit the parent's
    torch/numpy/random state, so two workers can produce identical
    augmentation streams (and the run is not reproducible across
    num_workers settings). ``torch.initial_seed()`` already contains the
    worker-specific seed derived from the loader's generator.
    """
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _maybe_subset(dataset, n, seed: int):
    """Apply ``cfg.train_subset`` with a seeded permutation (None = full set).

    Used so smoke/budget runs can train on a small, REPRODUCIBLE slice
    instead of shrinking the epoch count (which would change the LR
    schedule) or relying on a non-deterministic ``torch.utils.data.random_split``.
    """
    if n is None or int(n) >= len(dataset):
        return dataset
    idx = torch.randperm(len(dataset), generator=_loader_generator(seed))[: int(n)].tolist()
    return Subset(dataset, idx)


def build_dataloaders(cfg: TrainConfig):
    """Build train / eval / diagnostic dataloaders.

    Returns: ``(scm, train_loader, probe_train_loader, corr_loader,
    uncorr_loader, eval_loader)``

      * ``train_loader`` — two augmented views per sample (training objective)
      * ``eval_loader`` — HELD-OUT two-view loader; the validation loss used
        for best-model selection and plateau early stopping
        (see :func:`build_eval_contrastive_loader`)
      * ``probe_train_loader``, ``corr_loader``, ``uncorr_loader`` —
        SINGLE-view, normalized loaders for the ITG probe and its correlated /
        uncorrelated test sets (ITG predicts a label from one view)
    """
    train_kwargs = {
        "batch_size": cfg.batch_size,
        "shuffle": True,
        "num_workers": cfg.num_workers,
        "pin_memory": True,
        "drop_last": True,
        "generator": _loader_generator(cfg.seed),
        "worker_init_fn": _seed_worker,
    }
    eval_kwargs = {
        **train_kwargs,
        "shuffle": False,
        "drop_last": False,
        "generator": _loader_generator(cfg.seed + 1000),
    }

    if cfg.dataset == "colored_mnist":
        train_transform = build_contrastive_transform(
            "colored_mnist", aug_strength=cfg.aug_strength
        )
        eval_transform = build_eval_transform("colored_mnist")

        # Base datasets return tinted tensors (no augmentation)
        train_base = ColoredMNIST(
            root=cfg.data_root, split="train",
            p_corr=cfg.colored_mnist_p_corr, seed=cfg.seed,
        )
        # Validation split carved from the 60k train set (cmnist_val_size),
        # drawn with a fixed seed so every run/method validates on the SAME
        # samples.
        n_val = min(int(cfg.cmnist_val_size), len(train_base))
        indices = torch.randperm(len(train_base), generator=_loader_generator(7)).tolist()
        val_base = Subset(train_base, indices[:n_val])
        train_base = Subset(train_base, indices[n_val:])

        # ITG probe training — base dataset, single views, normalized
        probe_train_loader = DataLoader(
            _maybe_subset(NormalizedViewDataset(train_base, eval_transform), cfg.train_subset, cfg.seed), **eval_kwargs
        )

        # For contrastive training — wrap with paired augmentations
        train_dataset = _maybe_subset(
            ContrastiveDataset(train_base, transform=train_transform),
            cfg.train_subset, cfg.seed,
        )
        train_loader = DataLoader(train_dataset, **train_kwargs)

        # Correlated / uncorrelated test sets (single view, normalized)
        corr_loader = None
        if not cfg.selection_only:
            corr_base = ColoredMNIST(
                root=cfg.data_root, split="test",
                p_corr=cfg.colored_mnist_p_corr, seed=cfg.seed + 1,
            )
            uncorr_base = ColoredMNIST(root=cfg.data_root, split="test", p_corr=0.0, seed=cfg.seed + 2)
            anti_base = ColoredMNIST(root=cfg.data_root, split="test", p_corr=0.0, seed=cfg.seed + 3, mode="anti")
            corr_loader = {name: DataLoader(NormalizedViewDataset(ds, eval_transform), **eval_kwargs)
                           for name, ds in (("corr", corr_base), ("interv", uncorr_base), ("anti", anti_base))}
        uncorr_loader = None

        eval_loader = build_eval_contrastive_loader(
            val_base, train_transform, cfg.batch_size,
            num_workers=cfg.num_workers, seed=cfg.seed + 2000,
        )

    elif cfg.dataset == "waterbirds":
        train_base = WaterbirdsWrapper(root=cfg.data_root, split="train", augment=None,
                                       resolution=cfg.resolution)
        val_pil = WaterbirdsWrapper(root=cfg.data_root, split="val", augment=None,
                                    resolution=cfg.resolution)
        train_transform = build_contrastive_transform(
            "waterbirds", cfg.resolution, aug_strength=cfg.aug_strength
        )
        train_dataset = _maybe_subset(
            ContrastiveDataset(train_base, transform=train_transform),
            cfg.train_subset, cfg.seed,
        )
        train_loader = DataLoader(train_dataset, **train_kwargs)
        # augment=False already applies resize + center-crop + ImageNet stats
        # inside the wrapper, so no extra eval transform is needed.
        probe_train_loader = DataLoader(
            WaterbirdsWrapper(root=cfg.data_root, split="train", augment=False,
                              resolution=cfg.resolution),
            **eval_kwargs,
        )
        corr_loader = None
        if not cfg.selection_only:
            test_dataset = WaterbirdsWrapper(root=cfg.data_root, split="test", augment=False,
                                             resolution=cfg.resolution)
            corr_loader = {"test": DataLoader(test_dataset, **eval_kwargs)}
        uncorr_loader = None
        eval_loader = build_eval_contrastive_loader(
            val_pil, train_transform, cfg.batch_size,
            num_workers=cfg.num_workers, seed=cfg.seed + 2000,
        )

    elif cfg.dataset == "scm":
        scm = get_scm(
            cfg.scm_name,
            causal_parents=cfg.scm_causal_parents,
            confounded_pair=tuple(cfg.scm_confounded_pair),
            confounder_noise_scale=cfg.scm_confounder_noise_scale,
            seed=cfg.scm_seed,
            nuisance_dist=cfg.scm_nuisance_dist,
            obs_noise_std=cfg.scm_obs_noise_std,
        )
        # Rendering happens in __getitem__, so workers add little; keep 0 to
        # avoid re-instantiating the renderer in every worker process.
        scm_kwargs = {**train_kwargs, "num_workers": 0, "pin_memory": False}
        scm_eval_kwargs = {**scm_kwargs, "shuffle": False, "drop_last": False}
        train_dataset = _maybe_subset(
            SCMDataset(scm, size=cfg.scm_train_size, seed=cfg.seed),
            cfg.train_subset, cfg.seed,
        )
        # Held-out splits use disjoint latents (different dataset seed), but
        # the same renderer (scm.seed), so eval measures generalization rather
        # than re-using the training latents.
        probe_dataset = SCMDataset(scm, size=cfg.scm_val_size, seed=cfg.seed + 1)
        corr_dataset = SCMDataset(scm, size=cfg.scm_val_size, seed=cfg.seed + 2)
        uncorr_dataset = SCMDataset(scm, size=cfg.scm_val_size, seed=cfg.seed + 3)
        eval_dataset = SCMDataset(scm, size=cfg.scm_val_size, seed=cfg.seed + 4)
        train_loader = DataLoader(train_dataset, **scm_kwargs)
        probe_train_loader = DataLoader(probe_dataset, **scm_eval_kwargs)
        corr_loader = DataLoader(corr_dataset, **scm_eval_kwargs)
        uncorr_loader = DataLoader(uncorr_dataset, **scm_eval_kwargs)
        eval_loader = DataLoader(eval_dataset, **scm_eval_kwargs)
        return (scm, train_loader, probe_train_loader, corr_loader,
                uncorr_loader, eval_loader)

    else:
        raise ValueError(f"Unknown dataset '{cfg.dataset}'")

    return (None, train_loader, probe_train_loader, corr_loader,
            uncorr_loader, eval_loader)


class _ContrastiveWithRegularizer(torch.nn.Module):
    """Wraps an NTXentLoss contrastive term with a regularizer.

    The regularizer is expected to return (loss, metrics_dict).
    Total = contrastive_loss + regularizer_loss.
    """

    def __init__(self, contrastive, regularizer):
        super().__init__()
        self.contrastive = contrastive
        self.regularizer = regularizer

    def forward(self, z1, z2, h1=None, h2=None):
        c_loss = self.contrastive(z1, z2)
        r_loss, r_metrics = self.regularizer(z1, z2, h1, h2)
        total = c_loss + r_loss
        metrics = {"contrastive_loss": c_loss.item(), "total_loss": total.item()}
        for k, v in r_metrics.items():
            if k != "total_loss":
                metrics[k] = v
        return total, metrics


def resolve_hsic_sigma(cfg: TrainConfig):
    """Map ``sigma_mode`` to the ``sigma`` argument of the HSIC losses.

    * ``per_column_median`` (default) -> ``None``: the estimators compute a
      detached median bandwidth for EACH coordinate (the audit's row-wise
      bandwidth P0 — a shared p-dimensional bandwidth over-smooths the 1-D
      kernels CIR actually needs).
    * ``fixed`` -> ``cfg.hsic_sigma``: one bandwidth for every column.
    """
    if cfg.sigma_mode == "per_column_median":
        return None
    if cfg.sigma_mode == "fixed":
        if cfg.hsic_sigma is None or float(cfg.hsic_sigma) <= 0:
            raise ValueError(
                "sigma_mode='fixed' requires a positive hsic_sigma "
                f"(got {cfg.hsic_sigma})"
            )
        return float(cfg.hsic_sigma)
    raise ValueError(
        f"Unknown sigma_mode '{cfg.sigma_mode}'. "
        "Choose 'per_column_median' or 'fixed'."
    )


def build_model_and_loss(cfg: TrainConfig, device: torch.device):
    """Build encoder and loss module."""
    encoder = Encoder(
        backbone_name=cfg.backbone,
        proj_hidden_dim=cfg.proj_hidden_dim,
        proj_out_dim=cfg.proj_out_dim,
        img_size=cfg.img_size,
        pretrained=cfg.pretrained,
        small_image_stem=cfg.small_image_stem,
    ).to(device)

    hsic_sigma = resolve_hsic_sigma(cfg)

    if cfg.method == "simclr":
        loss_fn = SimCLR(temperature=cfg.temperature)
    elif cfg.method == "simclr_marginal":
        loss_fn = SimCLRMarginalHSIC(
            temperature=cfg.temperature,
            hsic_lambda=cfg.hsic_lambda,
            sigma=hsic_sigma,
        )
    elif cfg.method == "barlow_twins":
        loss_fn = BarlowTwins(lambd=cfg.bt_lambd)
    elif cfg.method == "vicreg":
        loss_fn = VICReg(
            sim_coeff=cfg.vicreg_sim_coeff,
            std_coeff=cfg.vicreg_std_coeff,
            cov_coeff=cfg.vicreg_cov_coeff,
        )
    elif cfg.method == "resid_cov":
        # Ablation-ladder rung: same NT-Xent + the same residuals as CIR, but
        # a linear decorrelation penalty instead of the kernel HSIC sum.
        loss_fn = ResidCov(
            temperature=cfg.temperature,
            hsic_lambda=cfg.hsic_lambda,
            residual_mode=cfg.cir_residual_mode,
            residual_source="encoder" if cfg.cir_on == "encoder" else "projection",
        )
    elif cfg.method == "cir":
        contrastive = NTXentLoss(temperature=cfg.temperature)
        regularizer = CIRLoss(
            hsic_mode=cfg.hsic_mode,
            hsic_sigma=hsic_sigma,
            rff_dim=cfg.rff_dim,
            residual_mode=cfg.cir_residual_mode,
        )
        def loss_fn(z1, z2, h1, h2):
            c_loss = contrastive(z1, z2)
            if cfg.cir_on == "encoder":
                r_loss = regularizer(h1, h2)
            else:
                r_loss = regularizer(z1, z2)
            total = c_loss + cfg.hsic_lambda * r_loss
            return total, {
                "contrastive_loss": c_loss.item(),
                "cir_loss": r_loss.item(),
                **regularizer.last_stats,
                "total_loss": total.item(),
            }
        # Exposed for inspection/tests: the CIR config must actually reach the
        # regularizer (sigma_mode, cir_residual_mode were previously inert).
        loss_fn.regularizer = regularizer
        loss_fn.contrastive = contrastive
    elif cfg.method == "circe":
        loss_fn = _ContrastiveWithRegularizer(
            NTXentLoss(temperature=cfg.temperature),
            CIRCE(dim=cfg.proj_out_dim, hsic_lambda=cfg.hsic_lambda,
                  hsic_sigma=hsic_sigma),
        )
    else:
        raise ValueError(f"Unknown method '{cfg.method}'")

    return encoder, loss_fn


def train_epoch(encoder, loss_fn, loader, optimizer, scheduler, cfg, device, epoch,
                scaler=None, use_amp=False):
    encoder.train()
    total_losses = []

    pbar = tqdm(loader, desc=f"Epoch {epoch}", leave=False)
    for step, batch in enumerate(pbar):
        if len(batch) == 4:
            x1, x2, y, spurious = batch
        else:
            raise ValueError("Contrastive loaders must yield (x1, x2, y, spurious)")

        x1, x2 = x1.to(device), x2.to(device)
        optimizer.zero_grad()

        if use_amp:
            with torch.autocast(device_type="cuda"):
                h1, z1 = encoder(x1)
                h2, z2 = encoder(x2)
                loss, metrics = loss_fn(z1, z2, h1, h2)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            h1, z1 = encoder(x1)
            h2, z2 = encoder(x2)
            loss, metrics = loss_fn(z1, z2, h1, h2)
            loss.backward()
            optimizer.step()

        if step % cfg.log_every == 0 and "resid_rms" in metrics:
            cfg.__dict__.setdefault("_step_stats", []).append({"epoch": epoch, "step": step,
                **{k: metrics[k] for k in ("resid_rms", "mean_abs_offdiag_corr", "sigma_median")}})
        total_losses.append(metrics.get("total_loss", loss.item()))
        if scheduler is not None:
            scheduler.step()

        pbar.set_postfix({"loss": f"{total_losses[-1]:.4f}"})

    return float(np.mean(total_losses))


@torch.no_grad()
def evaluate(encoder, loss_fn, loader, device, use_amp=False):
    encoder.eval()
    losses = []
    for batch in loader:
        if len(batch) == 4:
            x1, x2, y, spurious = batch
        else:
            raise ValueError("Contrastive loaders must yield (x1, x2, y, spurious)")
        x1, x2 = x1.to(device), x2.to(device)
        if use_amp:
            with torch.autocast(device_type="cuda"):
                h1, z1 = encoder(x1)
                h2, z2 = encoder(x2)
                loss, metrics = loss_fn(z1, z2, h1, h2)
        else:
            h1, z1 = encoder(x1)
            h2, z2 = encoder(x2)
            loss, metrics = loss_fn(z1, z2, h1, h2)
        losses.append(metrics.get("total_loss", loss.item()))
    return float(np.mean(losses))


@torch.no_grad()
def evaluate_contrastive(encoder, loader, device, temperature=0.1):
    """Unregularized held-out NT-Xent for method-independent epoch selection."""
    encoder.eval()
    criterion = NTXentLoss(temperature=temperature)
    losses = []
    for x1, x2, _, _ in loader:
        if len(x1) < 2:
            continue
        _, z1 = encoder(x1.to(device))
        _, z2 = encoder(x2.to(device))
        losses.append(float(criterion(z1, z2)))
    if not losses:
        raise ValueError("validation requires at least one batch with two examples")
    return float(np.mean(losses))


def _build_scheduler(cfg: TrainConfig, optimizer, steps_per_epoch: int):
    """Per-batch LR schedule: optional linear warmup + the configured decay.

    ``lr_warmup_epochs`` was an inert config field; it is now implemented as a
    linear ramp over ``lr_warmup_epochs * steps_per_epoch`` optimizer steps.

    The cosine branch is numerically equivalent to the previous
    ``CosineAnnealingLR(T_max=epochs*steps)`` stepped once per batch
    (eta_min = 0), so warmup=0 reproduces the old schedule exactly.

    The ``step`` branch previously used ``StepLR(step_size=60)`` while being
    stepped once per BATCH, i.e. it decayed after 60 optimizer steps (~0.25
    epoch). It now decays every 60 EPOCHS, which is what a "step schedule"
    means; no config in the registry selects it.
    """
    if cfg.lr_schedule not in ("cosine", "step"):
        raise ValueError(
            f"Unknown lr_schedule '{cfg.lr_schedule}'. Choose 'cosine' or 'step'."
        )
    total_steps = max(1, int(cfg.epochs) * steps_per_epoch)
    warmup_steps = max(0, int(cfg.lr_warmup_epochs) * steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return (step + 1) / warmup_steps
        t = step - warmup_steps
        if cfg.lr_schedule == "cosine":
            span = max(1, total_steps - warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * min(t, span) / span))
        epoch = t // max(1, steps_per_epoch)
        return 0.1 ** (epoch // 60)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def json_safe(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def selection_metric(cfg, encoder, scm, probe_train_loader, device):
    """Compute the preregistered selection statistic without reading test data."""
    if cfg.dataset == "scm":
        result = average_causal_sensitivity(
            encoder, scm, n_samples=cfg.acs_n_samples, delta=cfg.acs_delta,
            device=device, representation=cfg.acs_on, references=False,
            target="nuisance", seed=cfg.seed + 100000)
        return float(result["acs"])
    kwargs = dict(batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers,
                  pin_memory=device.type == "cuda")
    if cfg.dataset == "colored_mnist":
        base = ColoredMNIST(root=cfg.data_root, split="train", p_corr=0.0,
                            seed=cfg.seed + 100000, download=False)
        n_val = min(int(cfg.cmnist_val_size), len(base))
        if not n_val:
            raise ValueError("interventional validation split is empty")
        indices = torch.randperm(len(base), generator=_loader_generator(7))[:n_val].tolist()
        dataset = NormalizedViewDataset(Subset(base, indices), build_eval_transform("colored_mnist"))
        loader = DataLoader(dataset, **kwargs)
        result = invariance_to_spurious_correlation(
            encoder, probe_train_loader, {"corr": loader, "interv": loader},
            device=device, C=cfg.itg_C, seed=cfg.seed)
        return float(result["acc_interv"])
    if cfg.dataset == "waterbirds":
        dataset = WaterbirdsWrapper(root=cfg.data_root, split="val", augment=False,
                                    resolution=cfg.resolution)
        result = invariance_to_spurious_correlation(
            encoder, probe_train_loader, {"test": DataLoader(dataset, **kwargs)},
            device=device, C=cfg.itg_C, seed=cfg.seed, waterbirds=True)
        return float(result["acc_worst_group"])
    raise ValueError(f"unknown dataset for selection: {cfg.dataset}")


def main(cfg: TrainConfig):
    set_seed(cfg.seed)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    # Explicit startup log so the resolved backbone/resolution are visible in
    # every run (protects against accidental --backbone resnet50 overrides on
    # the main Table 1 protocol, which should be resnet18 per the paper).
    print(f"Resolved run config: method={cfg.method} dataset={cfg.dataset} "
          f"backbone={cfg.backbone} resolution={cfg.resolution} "
          f"pretrained={cfg.pretrained} img_size={cfg.img_size}")

    if cfg.run_name is None:
        cfg.run_name = f"{cfg.method}_{cfg.dataset}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    output_dir = Path(cfg.output_dir) / cfg.run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    existing_metrics = output_dir / "metrics.json"
    if cfg.resume and existing_metrics.exists():
        with existing_metrics.open() as f:
            previous_metrics = json.load(f)
        if previous_metrics.get("completed"):
            previous_config = previous_metrics.get("meta", {}).get("config", {})
            expected_config = asdict(cfg)
            previous_config = {k: v for k, v in previous_config.items() if k != "resume"}
            expected_config.pop("resume", None)
            if previous_config != expected_config:
                raise ValueError("Completed run's configuration does not match the requested resume")
            print(f"Completed run found; preserving {existing_metrics}")
            return

    config_path = output_dir / "config.json"
    expected_config = asdict(cfg)
    if cfg.resume and not find_latest_ckpt(cfg, output_dir):
        raise ValueError("Cannot resume: no checkpoint exists for this run")
    if config_path.exists():
        with config_path.open() as f:
            previous_config = json.load(f)
        comparable = dict(expected_config)
        previous_config.pop("resume", None)
        comparable.pop("resume", None)
        if previous_config != comparable:
            raise ValueError("Existing run configuration does not match the request")
        if not cfg.resume:
            raise ValueError("Existing run directory requires explicit resume")
    else:
        with config_path.open("w") as f:
            json.dump(expected_config, f, indent=2, default=str)

    # Data
    (scm, train_loader, probe_train_loader, corr_loader, uncorr_loader,
     eval_loader) = build_dataloaders(cfg)
    if cfg.dataset == "scm":
        print(f"SCM mode: using '{cfg.scm_name}' with causal parents {cfg.scm_causal_parents}")

    encoder, loss_fn = build_model_and_loss(cfg, device)
    if isinstance(loss_fn, torch.nn.Module):
        loss_fn.to(device)

    params = list(encoder.parameters())
    if isinstance(loss_fn, torch.nn.Module):
        params += list(loss_fn.parameters())
    optimizer = torch.optim.Adam(params, lr=cfg.lr)

    scheduler = _build_scheduler(cfg, optimizer, steps_per_epoch=len(train_loader))

    use_amp = bool(cfg.amp) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    run_started = time.time()
    # Reproducibility metadata (git hash, versions, full config)
    meta = _collect_repro_meta(cfg)
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)

    best_loss = float("inf")
    best_loss_epoch = 0
    history = {"train_loss": [], "eval_loss": [], "acs": [], "itg_drop": []}

    start_epoch = 1
    ckpt_dir = resolve_ckpt_dir(cfg, output_dir)
    latest_ckpt = ckpt_dir / "latest.pt"
    if cfg.resume and latest_ckpt.exists():
        print(f"Resuming from {latest_ckpt}")
        ckpt = torch.load(latest_ckpt, map_location=device, weights_only=False)
        if ckpt.get("selection_criterion") != "val_ntxent_v1":
            raise ValueError("Checkpoint uses an incompatible or unknown selection criterion; "
                             "start a new run directory rather than resuming it.")
        saved_config = dict(ckpt.get("config", {}))
        expected_checkpoint_config = asdict(cfg)
        saved_config.pop("resume", None)
        expected_checkpoint_config.pop("resume", None)
        if saved_config != expected_checkpoint_config:
            raise ValueError("Checkpoint configuration does not match the request")
        encoder.load_state_dict(ckpt["encoder_state_dict"])
        if isinstance(loss_fn, torch.nn.Module) and "loss_state_dict" in ckpt:
            loss_fn.load_state_dict(ckpt["loss_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None and "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if scaler is not None and "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        rng_state = ckpt.get("rng_state")
        if rng_state:
            torch.set_rng_state(rng_state["torch"])
            if rng_state.get("torch_cuda") and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(rng_state["torch_cuda"])
            np.random.set_state(rng_state["numpy"])
            random.setstate(rng_state["python"])
        history = ckpt["history"]
        start_epoch = ckpt["epoch"] + 1
        best_loss = ckpt.get("best_loss", float("inf"))
        best_loss_epoch = ckpt.get("best_loss_epoch", 0)
        print(f"Resumed at epoch {start_epoch} (best_loss={best_loss:.4f})")

        if start_epoch > cfg.epochs:
            print("Checkpoint reached the epoch budget; completing final diagnostics.")

    timing_csv = output_dir / "timing.csv"
    timing_exists = timing_csv.exists()

    early_stopped = False
    epoch = start_epoch - 1
    for epoch in range(start_epoch, cfg.epochs + 1):
        epoch_start = time.time()
        train_loss = train_epoch(
            encoder, loss_fn, train_loader, optimizer, scheduler, cfg, device, epoch,
            scaler=scaler, use_amp=use_amp,
        )
        elapsed = time.time() - epoch_start
        history["train_loss"].append(train_loss)
        if hasattr(cfg, "_step_stats"):
            history["cir_stats"] = list(cfg._step_stats)

        # Per-epoch timing log (track real compute cost)
        with open(timing_csv, "a", newline="") as f:
            writer = csv.writer(f)
            if not timing_exists:
                writer.writerow(["epoch", "timestamp_utc", "wall_seconds",
                                 "batches", "samples_per_sec"])
                timing_exists = True
            n_batches = len(train_loader) if train_loader is not None else 0
            writer.writerow([
                epoch, datetime.now(timezone.utc).isoformat(), f"{elapsed:.2f}",
                n_batches, f"{cfg.batch_size * n_batches / elapsed:.1f}" if elapsed > 0 else "0",
            ])

        if (epoch % cfg.eval_every == 0 or epoch == cfg.epochs) and eval_loader is not None:
            # Report total loss, but select epochs with the common,
            # unregularized two-view contrastive criterion.
            eval_loss = evaluate(encoder, loss_fn, eval_loader, device, use_amp=use_amp)
            history["eval_loss"].append(eval_loss)
            selection_loss = evaluate_contrastive(encoder, eval_loader, device, cfg.temperature)
            history.setdefault("val_contrastive_loss", []).append(selection_loss)
            print(f"Epoch {epoch}: train_loss={train_loss:.4f}, eval_loss={eval_loss:.4f}")

            # Diagnostics
            if cfg.dataset == "scm":
                acs_result = average_causal_sensitivity(
                    encoder, scm, n_samples=cfg.acs_n_samples,
                    delta=cfg.acs_delta, device=device,
                    representation=cfg.acs_on, references=False,
                )
                history["acs"].append(acs_result["acs"])
                nuisance_result = average_causal_sensitivity(
                    encoder, scm, n_samples=cfg.acs_n_samples,
                    delta=cfg.acs_delta, device=device, representation=cfg.acs_on,
                    references=False, target="nuisance")
                history.setdefault("acs_causal", []).append(acs_result["acs"])
                history.setdefault("acs_nuisance", []).append(nuisance_result["acs"])
                history.setdefault("acs_selectivity", []).append(
                    acs_result.get("selectivity")
                )
                print(f"  ACS concentration: {acs_result['concentration']:.4f} "
                      f"selectivity: {acs_result.get('selectivity', float('nan')):.4f}")

            # Save best model + plateau early-stop bookkeeping.
            # Improvement must exceed plateau_min_improve (relative) to count.
            if selection_loss < best_loss:
                best_loss = selection_loss
                best_loss_epoch = epoch
                torch.save(encoder.state_dict(), output_dir / "best.pt")

            if (cfg.plateau_early_stop and best_loss_epoch > 0
                    and epoch - best_loss_epoch >= cfg.plateau_patience):
                print("=" * 70)
                print(f"PLATEAU STOP: stopped at epoch {epoch} "
                      f"(best val_contrastive_loss={best_loss:.4f} at epoch {best_loss_epoch}, "
                      f"patience={cfg.plateau_patience})")
                print("=" * 70)
                history["early_stop_epoch"] = epoch
                early_stopped = True
                break

        if epoch % cfg.ckpt_every == 0:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            ckpt_dict = {
                "epoch": epoch,
                "selection_criterion": "val_ntxent_v1",
                "encoder_state_dict": encoder.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "history": history,
                "best_loss": best_loss,
                "best_loss_epoch": best_loss_epoch,
                "config": asdict(cfg),
                "rng_state": {
                    "torch": torch.get_rng_state(),
                    "torch_cuda": (list(torch.cuda.get_rng_state_all())
                                   if torch.cuda.is_available() else None),
                    "numpy": np.random.get_state(),
                    "python": random.getstate(),
                },
            }
            if isinstance(loss_fn, torch.nn.Module):
                ckpt_dict["loss_state_dict"] = loss_fn.state_dict()
            if scheduler is not None:
                ckpt_dict["scheduler_state_dict"] = scheduler.state_dict()
            if scaler is not None:
                ckpt_dict["scaler_state_dict"] = scaler.state_dict()
            torch.save(ckpt_dict, ckpt_dir / f"epoch_{epoch}.pt")
            torch.save(ckpt_dict, latest_ckpt)

        payload = dict(history)
        payload["meta"] = {**meta, "wall_clock_seconds": time.time() - run_started}
        payload["epochs_run"] = len(history["train_loss"])
        payload["early_stopped"] = early_stopped
        with open(output_dir / "metrics.json", "w") as f:
            json.dump(payload, f, indent=2)

    # Always refresh the final loss even when the epoch is not eval_every-aligned.
    if history["train_loss"] and (not history["eval_loss"] or (epoch % cfg.eval_every)):
        history["eval_loss"].append(
            evaluate(encoder, loss_fn, eval_loader, device, use_amp=use_amp)
        )

    # --- Final reporting (config ``report_at``) ---------------------------
    # "best_val": reload best.pt — the checkpoint with the lowest held-out
    # unregularized two-view contrastive loss — so reported metrics describe the selected model
    # instead of whatever epoch training happened to end on. "last": keep the
    # final-epoch weights. Diagnostics are recomputed on the reported model
    # once, so the numbers in metrics.json["final"] are internally consistent.
    reported_from = "last"
    if cfg.report_at == "best_val":
        best_pt = output_dir / "best.pt"
        if best_pt.exists():
            encoder.load_state_dict(
                torch.load(best_pt, map_location=device, weights_only=True)
            )
            reported_from = f"best_val (epoch {best_loss_epoch})"
        else:
            reported_from = "last (best.pt missing: eval never ran)"

    final_block = {
        "report_at": cfg.report_at,
        "reported_from": reported_from,
        "best_loss": None if best_loss == float("inf") else best_loss,
        "best_loss_epoch": best_loss_epoch,
    }
    if cfg.selection_only:
        final_block["val_metric"] = selection_metric(cfg, encoder, scm, probe_train_loader, device)
        final_block["report_epoch"] = best_loss_epoch if reported_from.startswith("best_val") else epoch
        final_block["report_at"] = reported_from
        payload = dict(history, completed=True, final=final_block,
                       meta={**meta, "wall_clock_seconds": time.time() - run_started},
                       epochs_run=len(history["train_loss"]), early_stopped=early_stopped)
        with open(output_dir / "metrics.json", "w") as f:
            json.dump(payload, f, indent=2, default=str)
        return
    if eval_loader is not None:
        final_block["eval_loss"] = evaluate(
            encoder, loss_fn, eval_loader, device, use_amp=use_amp
        )
    if cfg.dataset == "scm" and scm is not None:
        for rep in ("encoder", "projection"):
            result = average_causal_sensitivity(encoder, scm, n_samples=cfg.acs_n_samples,
                delta=cfg.acs_delta, device=device, representation=rep, seed=cfg.seed)
            final_block["acs_" + rep] = json_safe(result)
            nuisance = average_causal_sensitivity(encoder, scm, n_samples=cfg.acs_n_samples,
                delta=cfg.acs_delta, device=device, representation=rep, seed=cfg.seed,
                target="nuisance")
            final_block["acs_" + rep]["nuisance"] = json_safe(nuisance)
            if cfg.scm_name == "causal_chain":
                total = average_causal_sensitivity(encoder, scm, n_samples=cfg.acs_n_samples,
                    delta=cfg.acs_delta, device=device, representation=rep,
                    propagate=True, seed=cfg.seed, references=False)
                final_block["acs_" + rep]["acs_total"] = total["acs"]
        final_block["acs"] = final_block["acs_" + cfg.acs_on]
        final_block["acs_causal"] = final_block["acs"]["acs"]
        final_block["acs_nuisance"] = final_block["acs"]["nuisance"]["acs"]
    if cfg.dataset in ("colored_mnist", "waterbirds"):
        final_block["itg"] = invariance_to_spurious_correlation(
            encoder, probe_train_loader, corr_loader, device=device, C=cfg.itg_C,
            seed=cfg.seed, waterbirds=cfg.dataset == "waterbirds")
        final_block.update(pretrained=cfg.pretrained, resolution=cfg.resolution, backbone=cfg.backbone)
    final_block["report_epoch"] = best_loss_epoch if reported_from.startswith("best_val") else epoch
    final_block["report_at"] = reported_from

    payload = dict(history)
    payload["completed"] = True
    payload["final"] = final_block
    payload["meta"] = {**meta, "wall_clock_seconds": time.time() - run_started}
    payload["epochs_run"] = len(history["train_loss"])
    payload["early_stopped"] = early_stopped
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(payload, f, indent=2, default=str)
    status = "early-stopped" if early_stopped else "complete"
    print(f"Training {status}. Results in {output_dir}")
    print(f"Reported from: {reported_from}")


def _coerce_override(value: str, current, field_name: str):
    """Convert a CLI string into the type of the TrainConfig field it sets.

    The old parser paired unknown ``--flags`` with ``zip()`` and applied
    ``type(current)(v)`` blindly: booleans became ``bool("false") == True``,
    lists raised, and any typo'd flag was silently dropped. Here the target
    type comes from the dataclass field itself and bad values are errors.
    """
    try:
        if value.strip().lower() == "none" and field_name in {"scm_name", "hsic_sigma", "train_subset", "run_name"}:
            return None
        if isinstance(current, bool):
            low = str(value).strip().lower()
            if low in ("1", "true", "yes", "on"):
                return True
            if low in ("0", "false", "no", "off"):
                return False
            raise ValueError(f"expected a boolean, got '{value}'")
        if isinstance(current, int):
            return int(value)
        if isinstance(current, float):
            return float(value)
        if isinstance(current, list):
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError:
                parsed = [int(x) for x in str(value).split(",") if x.strip()]
            if not isinstance(parsed, list):
                raise ValueError(f"expected a JSON list or comma list, got '{value}'")
            return parsed
        if current is None:
            # Optional fields: infer int -> float -> str.
            for cast in (int, float):
                try:
                    return cast(value)
                except (TypeError, ValueError):
                    pass
            return value
        return str(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            f"invalid value for --{field_name}: {value!r} ({exc})"
        ) from exc


def build_arg_parser() -> argparse.ArgumentParser:
    """Strict CLI: documented flags plus a typed override for EVERY config field."""
    parser = argparse.ArgumentParser(
        prog="experiments/train.py",
        description="Train CIR or a baseline on Colored MNIST / Waterbirds / synthetic SCM.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=str, required=True,
                        choices=sorted(CONFIG_REGISTRY),
                        help="Named run configuration from experiments/configs.py")
    parser.add_argument("--run_name", type=str, default=None,
                        help="Explicit run name (default: {method}_{dataset}_{timestamp})")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from the latest.pt checkpoint for this run")
    parser.add_argument("--ckpt-root", dest="ckpt_root", type=str, default=None,
                        help="Checkpoint root dir (default: cfg.ckpt_root, a Drive path on Colab)")
    parser.add_argument("--resolution", type=int, default=None,
                        help="Waterbirds input resolution in px (default: 128, configurable)")
    parser.add_argument("--max-epochs-with-plateau-check", action="store_true",
                        help="Enable plateau early stopping (no >0.5%% val improvement for "
                             "plateau_patience epochs -> stop)")
    parser.add_argument("--plateau-patience", type=int, default=None)
    parser.add_argument("--no-amp", action="store_true",
                        help="Disable mixed precision (fp32 training)")
    parser.add_argument("--backbone", type=str, default=None,
                        help="Override the config's default backbone. Must match the config "
                             "default unless --i-know-this-changes-backbone is also passed.")
    parser.add_argument("--i-know-this-changes-backbone", action="store_true",
                        help="Acknowledge that --backbone differs from the config's default "
                             "backbone (deliberate override).")

    # Every remaining TrainConfig field is overridable as --field value.
    declared = {action.dest for action in parser._actions}
    for f in fields(TrainConfig):
        if f.name in declared:
            continue
        parser.add_argument(
            f"--{f.name}", dest=f.name, type=str, default=None,
            help=f"override TrainConfig.{f.name}",
        )
    return parser


def parse_cli(argv=None) -> TrainConfig:
    """Parse argv into a fully resolved TrainConfig (kept importable for tests)."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cfg = get_config(args.config)
    default_backbone = cfg.backbone

    # Typed per-field overrides.
    for f in fields(TrainConfig):
        if f.name in {"resume", "run_name", "ckpt_root", "resolution", "backbone"}:
            continue
        raw = getattr(args, f.name, None)
        if raw is None:
            continue
        try:
            setattr(cfg, f.name, _coerce_override(raw, getattr(cfg, f.name), f.name))
        except argparse.ArgumentTypeError as exc:
            parser.error(str(exc))

    if args.run_name is not None:
        cfg.run_name = args.run_name
    if args.resume:
        cfg.resume = True
    if args.ckpt_root is not None:
        cfg.ckpt_root = args.ckpt_root
    if args.resolution is not None:
        cfg.resolution = args.resolution
    if args.max_epochs_with_plateau_check:
        cfg.plateau_early_stop = True
    if args.plateau_patience is not None:
        cfg.plateau_patience = args.plateau_patience
    if args.no_amp:
        cfg.amp = False

    # Guard against accidental --backbone overrides on the main protocol.
    # scaling_test.py sweeps backbones by building its own TrainConfig and
    # calling train_main() directly, so it never passes through this CLI path.
    if args.backbone is not None and args.backbone != default_backbone:
        if not args.i_know_this_changes_backbone:
            parser.error(
                f"--backbone {args.backbone} differs from the '{args.config}' "
                f"config's default backbone '{default_backbone}'. This would change the "
                "model for this run. Pass --i-know-this-changes-backbone to override "
                "deliberately."
            )
        print(f"NOTE: --backbone {args.backbone} explicitly overrides the '{args.config}' "
              f"default '{default_backbone}' (acknowledged via --i-know-this-changes-backbone).")
    if args.backbone is not None:
        cfg.backbone = args.backbone

    return cfg


if __name__ == "__main__":
    main(parse_cli())
