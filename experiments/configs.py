"""Centralized hyperparameter configurations.

All configs are frozen before each run and saved to the output directory.
Defaults match the paper's experimental setup.
"""

import copy
from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class TrainConfig:
    # Data
    dataset: str = "colored_mnist"          # "colored_mnist" | "waterbirds" | "scm"
    data_root: str = "./data"
    scm_name: Optional[str] = None          # "independent" | "causal_chain" | "confounded"
    scm_causal_parents: List[int] = field(default_factory=lambda: [0, 1])
    scm_confounded_pair: List[int] = field(default_factory=lambda: [0, 1])
    scm_confounder_noise_scale: float = 0.3
    # SCM benchmark seed: fixes the rendered decoder (the benchmark itself).
    # Separate from `seed`, which varies model init and data draws only.
    scm_seed: int = 1234
    scm_train_size: int = 20000
    scm_val_size: int = 2000
    # Unit-variance exogenous noise for nuisance dims:
    # "laplace" (default, non-Gaussian — required by the theory) |
    # "uniform" | "gaussian" (the ablation).
    scm_nuisance_dist: str = "laplace"
    scm_obs_noise_std: float = 0.0          # optional per-view pixel noise
    colored_mnist_p_corr: float = 0.9       # spurious correlation strength
    cmnist_val_size: int = 5000             # val split carved from the 60k train set

    # Model
    backbone: str = "resnet18"              # "resnet18" | "resnet50" | "small_cnn"
    pretrained: bool = False                # ImageNet pretrained (True for Waterbirds)
    img_size: int = 32                      # input size (32 for ColoredMNIST, 128 for Waterbirds; ViT-only)
    # CIFAR-style stem (3x3 stride-1 conv1, no maxpool) when img_size <= 64
    # and the backbone is not pretrained. Waterbirds (pretrained, 128px)
    # keeps the standard stem.
    small_image_stem: bool = True
    proj_hidden_dim: int = 2048
    proj_out_dim: int = 128                 # paper: output dim p = 128
    cir_on: str = "projection"              # paper: applied to projection head

    # Loss — paper defaults
    method: str = "cir"                     # "simclr" | "simclr_marginal" | "resid_cov" |
                                            # "barlow_twins" | "vicreg" | "cir" | "circe"
    temperature: float = 0.1                # paper: tau = 0.1
    hsic_mode: str = "rff"                  # "exact" | "rff" — RFF is practical for O(N)
    hsic_sigma: Optional[float] = None      # None = data-driven bandwidth (see sigma_mode)
    sigma_mode: str = "per_column_median"   # "per_column_median" | "fixed" (uses hsic_sigma)
    cir_residual_mode: str = "stacked_pm"   # "stacked_pm" (paper: [r1; -r1]) | "single" (r1 only)
    hsic_lambda: float = 0.05               # paper: lambda = 0.05 (from sweep)
    rff_dim: int = 128                      # paper: RFF dimension D = 128
    bt_lambd: float = 5e-3                  # Barlow Twins off-diag weight
    vicreg_sim_coeff: float = 25.0
    vicreg_std_coeff: float = 25.0
    vicreg_cov_coeff: float = 1.0

    # Training
    epochs: int = 200
    batch_size: int = 256
    lr: float = 3e-4                        # paper: SCM and CMNIST 3e-4; Waterbirds overrides to 1e-4
    lr_schedule: str = "cosine"
    # Linear LR warmup for this many epochs (0 = disabled). Implemented in
    # train.py; the paper protocol uses 0 (the field was previously inert).
    lr_warmup_epochs: int = 0
    seed: int = 0
    # Informational: number of seeds in the sweep this run belongs to; written
    # into metrics.json meta by the runners (per-cell runs set it to 1).
    num_seeds: int = 3                      # all results are mean ± std over seeds 0,1,2

    # Optional subset of the training set (number of samples). Used by the
    # smoke budget so tiny verification runs stay fast. None = full set.
    train_subset: Optional[int] = None

    # Logging / Checkpointing
    log_every: int = 10                     # steps between CIR diagnostics samples
    output_dir: str = "./outputs"
    run_name: Optional[str] = None
    resume: bool = False
    # Colab/Drive checkpointing. Checkpoints are written under ckpt_root/{run_name}
    # (mounted Drive path by default). On non-POSIX hosts (e.g. Windows dev boxes)
    # ckpt_root is ignored and {output_dir}/{run_name}/checkpoints is used instead.
    ckpt_root: str = "/content/drive/MyDrive/causal-cir-checkpoints"
    ckpt_every: int = 10

    # Mixed precision (only active on CUDA)
    amp: bool = True

    # Waterbirds compute reduction. 128x128 is a documented compute-constraint
    # deviation from the paper's original 256x256 design; applied identically
    # to all methods/baselines so cross-method comparison stays fair. Backbone
    # is resnet18 per the paper (Appendix B.2) for all Waterbirds methods.
    resolution: int = 128

    # Plateau early stopping: stop if validation loss has not improved by more
    # than plateau_min_improve (relative) for plateau_patience epochs.
    # Early stopping monitors held-out unregularized two-view NT-Xent (see
    # build_eval_contrastive_loader), never single-view batches.
    plateau_early_stop: bool = False         # paper runs use the fixed epoch budget
    plateau_patience: int = 15
    plateau_min_improve: float = 0.005       # 0.5%
    # Which epoch's model the FINAL reported metrics come from:
    # "best_val" (load best.pt, the min held-out contrastive loss epoch) or "last".
    report_at: str = "best_val"
    # Sweep runs write validation metrics only; never evaluate the test split.
    selection_only: bool = False

    # Hardware
    device: str = "cuda"
    num_workers: int = 4

    # Colored MNIST augmentation strength: "default" (crop + mild color jitter)
    # or "strong_color" (ColorJitter(0.8,0.8,0.8,0.2) + RandomGrayscale).
    aug_strength: str = "default"

    # Diagnostics
    eval_every: int = 5
    acs_n_samples: int = 2048
    acs_delta: float = 1.0
    # Which representation the headline ACS is computed on:
    # "encoder" (h) or "projection" (z). Both are logged.
    acs_on: str = "encoder"
    itg_C: float = 1.0


CONFIG_REGISTRY = {
    "config_cir_cmnist": TrainConfig(
        dataset="colored_mnist",
        backbone="resnet18",
        method="cir",
        hsic_lambda=0.05,
        hsic_mode="rff",
        rff_dim=128,
        temperature=0.1,
        epochs=200,
        batch_size=256,
        lr=3e-4,
    ),
    "config_simclr_cmnist": TrainConfig(
        dataset="colored_mnist",
        backbone="resnet18",
        method="simclr",
        temperature=0.1,
        epochs=200,
        batch_size=256,
        lr=3e-4,
    ),
    "config_barlow_cmnist": TrainConfig(
        dataset="colored_mnist",
        backbone="resnet18",
        method="barlow_twins",
        epochs=200,
        batch_size=256,
        lr=3e-4,
    ),
    "config_vicreg_cmnist": TrainConfig(
        dataset="colored_mnist",
        backbone="resnet18",
        method="vicreg",
        epochs=200,
        batch_size=256,
        lr=3e-4,
    ),
    "config_circe_cmnist": TrainConfig(
        dataset="colored_mnist",
        backbone="resnet18",
        method="circe",
        hsic_lambda=0.05,
        epochs=200,
        batch_size=256,
        lr=3e-4,
    ),
    "config_simclr_marginal_cmnist": TrainConfig(
        dataset="colored_mnist",
        backbone="resnet18",
        method="simclr_marginal",
        hsic_lambda=0.05,
        epochs=200,
        batch_size=256,
        lr=3e-4,
    ),
    "config_simclr_strongcolor_cmnist": TrainConfig(
        dataset="colored_mnist",
        backbone="resnet18",
        method="simclr",
        aug_strength="strong_color",
        epochs=200,
        batch_size=256,
        lr=3e-4,
    ),
    "config_resid_cov_cmnist": TrainConfig(
        dataset="colored_mnist",
        backbone="resnet18",
        method="resid_cov",
        hsic_lambda=0.05,
        epochs=200,
        batch_size=256,
        lr=3e-4,
    ),
    # SCM configs (Datasets A/B/C: Independent / Causal Chain / Confounded)
    "config_cir_scm_a": TrainConfig(
        dataset="scm",
        scm_name="independent",
        backbone="resnet18",
        method="cir",
        hsic_lambda=0.05,
        hsic_mode="rff",
        rff_dim=128,
        temperature=0.1,
        epochs=200,
        batch_size=256,
        lr=3e-4,
    ),
    "config_cir_scm_b": TrainConfig(
        dataset="scm",
        scm_name="causal_chain",
        backbone="resnet18",
        method="cir",
        hsic_lambda=0.05,
        hsic_mode="rff",
        rff_dim=128,
        temperature=0.1,
        epochs=200,
        batch_size=256,
        lr=3e-4,
    ),
    "config_cir_scm_c": TrainConfig(
        dataset="scm",
        scm_name="confounded",
        backbone="resnet18",
        method="cir",
        hsic_lambda=0.05,
        hsic_mode="rff",
        rff_dim=128,
        temperature=0.1,
        epochs=200,
        batch_size=256,
        lr=3e-4,
    ),
    # Residual-decorrelation ablation ladder (NT-Xent + off-diagonal residual
    # correlation penalty) on the three SCMs.
    "config_resid_cov_scm_a": TrainConfig(
        dataset="scm", scm_name="independent", backbone="resnet18",
        method="resid_cov", hsic_lambda=0.05, temperature=0.1,
        epochs=200, batch_size=256, lr=3e-4,
    ),
    "config_resid_cov_scm_b": TrainConfig(
        dataset="scm", scm_name="causal_chain", backbone="resnet18",
        method="resid_cov", hsic_lambda=0.05, temperature=0.1,
        epochs=200, batch_size=256, lr=3e-4,
    ),
    "config_resid_cov_scm_c": TrainConfig(
        dataset="scm", scm_name="confounded", backbone="resnet18",
        method="resid_cov", hsic_lambda=0.05, temperature=0.1,
        epochs=200, batch_size=256, lr=3e-4,
    ),
    # Waterbirds configs below: resnet18 @ 128px — matches paper Appendix B.2,
    # reduced resolution documented as a compute-constraint deviation. This is
    # the main Table 1 protocol; resnet50 appears only in scaling_test.py.
    "config_cir_waterbirds": TrainConfig(
        dataset="waterbirds",
        backbone="resnet18",
        pretrained=True,
        img_size=128,
        method="cir",
        hsic_lambda=0.05,
        hsic_mode="rff",
        rff_dim=128,
        temperature=0.1,
        epochs=100,
        batch_size=128,
        lr=1e-4,
    ),
    "config_simclr_waterbirds": TrainConfig(
        dataset="waterbirds",
        backbone="resnet18",
        pretrained=True,
        img_size=128,
        method="simclr",
        temperature=0.1,
        epochs=100,
        batch_size=128,
        lr=1e-4,
    ),
    "config_barlow_waterbirds": TrainConfig(
        dataset="waterbirds",
        backbone="resnet18",
        pretrained=True,
        img_size=128,
        method="barlow_twins",
        epochs=100,
        batch_size=128,
        lr=1e-4,
    ),
    "config_vicreg_waterbirds": TrainConfig(
        dataset="waterbirds",
        backbone="resnet18",
        pretrained=True,
        img_size=128,
        method="vicreg",
        epochs=100,
        batch_size=128,
        lr=1e-4,
    ),
    "config_simclr_marginal_waterbirds": TrainConfig(
        dataset="waterbirds",
        backbone="resnet18",
        pretrained=True,
        img_size=128,
        method="simclr_marginal",
        hsic_lambda=0.05,
        epochs=100,
        batch_size=128,
        lr=1e-4,
    ),
    "config_resid_cov_waterbirds": TrainConfig(
        dataset="waterbirds",
        backbone="resnet18",
        pretrained=True,
        img_size=128,
        method="resid_cov",
        hsic_lambda=0.05,
        epochs=100,
        batch_size=128,
        lr=1e-4,
    ),
}


def get_config(name: str) -> TrainConfig:
    """Return a deep copy of the registry entry.

    Callers must never receive the shared mutable instance: state leaked from
    one run (e.g. run_table1 mutating cfg) would silently change the next.
    """
    if name in CONFIG_REGISTRY:
        return copy.deepcopy(CONFIG_REGISTRY[name])
    raise ValueError(f"Unknown config '{name}'")
