"""Pairwise-coordinate HSIC estimators used by CIR.

The bandwidth heuristic is deliberately *per coordinate*. CIR operates on
columns of the residual matrix, so a row-wise p-dimensional distance silently
over-smooths its one-dimensional kernels.

Bandwidth selection (``sigma`` argument / ``sigma_mode`` config):
  - ``sigma=None`` (default; config ``sigma_mode="per_column_median"``):
    for each column j, sigma_j = median of |x_a - x_b| over off-diagonal
    pairs of that column. For large n the pairs are subsampled (a fixed,
    seeded draw of up to ~2048 pairs) so the estimate stays deterministic
    and cheap. Detached / computed under ``no_grad``; floored at 1e-6 only
    to avoid division by zero (collapsed columns are dropped instead).
  - ``sigma=float`` (config ``sigma_mode="fixed"``): one bandwidth for all
    columns.
"""

from typing import Optional
import math
import torch

# Subsample cap for the median heuristic (number of off-diagonal pairs).
_MAX_MEDIAN_PAIRS = 2048
# Floor only to avoid zero bandwidths; legitimate sigmas are never clamped up.
_SIGMA_FLOOR = 1e-6
# Fixed seed so pair subsampling is deterministic (keeps the estimator
# exactly scale-equivariant: the same pairs are drawn for the same n).
_PAIR_SEED = 12345


def _centering_matrix(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.eye(n, device=device, dtype=dtype) - torch.full(
        (n, n), 1.0 / n, device=device, dtype=dtype
    )


def biased_hsic_vstat(K: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
    """Biased HSIC V-statistic, ``tr(K H L H) / n**2``."""
    H = _centering_matrix(K.shape[0], K.device, K.dtype)
    return torch.trace(K @ H @ L @ H) / (K.shape[0] ** 2)


def _sample_pair_indices(n: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Off-diagonal sample pairs (a, b), a != b.

    Uses all n(n-1)/2 upper-triangular pairs when that is at most
    ``_MAX_MEDIAN_PAIRS``; otherwise draws a fixed seeded subsample of
    ``_MAX_MEDIAN_PAIRS`` random pairs (deterministic for a given n).
    """
    n_pairs_total = n * (n - 1) // 2
    if n_pairs_total <= _MAX_MEDIAN_PAIRS:
        triu = torch.triu_indices(n, n, offset=1, device=device)
        return triu[0], triu[1]
    gen = torch.Generator(device="cpu").manual_seed(_PAIR_SEED)
    p = _MAX_MEDIAN_PAIRS
    a = torch.randint(0, n, (p,), generator=gen)
    b = torch.randint(0, n, (p,), generator=gen)
    equal = a == b
    if equal.any():
        b = torch.where(equal, (b + 1) % n, b)
    return a.to(device), b.to(device)


def _coordinate_bandwidths(R: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Detached per-column median bandwidths and a mask of valid columns.

    For column j: median over off-diagonal pairs of |R[a, j] - R[b, j]|.
    Columns whose median is 0 (collapsed) are masked out; the rest are
    floored at ``_SIGMA_FLOOR``.
    """
    R32 = R.detach().float()
    n = R32.shape[0]
    if n < 2:
        return (torch.ones(R32.shape[1], device=R.device),
                torch.zeros(R32.shape[1], dtype=torch.bool, device=R.device))
    with torch.no_grad():
        a, b = _sample_pair_indices(n, R.device)
        distances = (R32[a] - R32[b]).abs()  # (P, p)
        sigma = distances.median(dim=0).values
    valid = sigma > 0
    return sigma.clamp_min(_SIGMA_FLOOR), valid


def _prepare(R: torch.Tensor, sigma: Optional[float]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return fp32 residuals and one bandwidth for each retained coordinate."""
    X = R.float()
    if sigma is None:
        bandwidths, valid = _coordinate_bandwidths(X)
    else:
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        bandwidths = torch.full((X.shape[1],), float(sigma), device=R.device)
        valid = torch.ones(X.shape[1], dtype=torch.bool, device=R.device)
    return X[:, valid], bandwidths[valid]


def _rbf_kernel_1d(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    diff = x[:, None] - x[None, :]
    return torch.exp(-diff.square() / (2.0 * sigma.square()))


def pairwise_hsic_exact(R: torch.Tensor, sigma: Optional[float] = None) -> torch.Tensor:
    """Sum HSIC over ordered unequal coordinate pairs in fp32.

    With ``sigma=None`` each non-collapsed coordinate uses its own detached
    median absolute pairwise difference. Collapsed coordinates contribute zero.
    """
    with torch.autocast(device_type=R.device.type, enabled=False):
        X, bandwidths = _prepare(R, sigma)
        n, p = X.shape
        if p < 2 or n < 2:
            return R.float().sum() * 0.0
        # K @ H subtracts each row mean. Stream coordinate kernels so exact
        # evaluation need not retain a p-by-n-by-n tensor when no gradient is
        # requested. Sum-of-Grams avoids a quadratic number of contractions.
        summed = None
        self_pairs = X.new_zeros(())
        for j in range(p):
            kernel = _rbf_kernel_1d(X[:, j], bandwidths[j])
            centered = kernel - kernel.mean(dim=-1, keepdim=True)
            summed = centered if summed is None else summed + centered
            self_pairs = self_pairs + torch.einsum("ab,ba->", centered, centered)
        all_pairs = torch.einsum("ab,ba->", summed, summed)
        return (all_pairs - self_pairs) / (n ** 2)


def pairwise_hsic_rff(R: torch.Tensor, sigma: Optional[float] = None,
                      n_features: int = 128, seed: int = 42) -> torch.Tensor:
    """RFF approximation to pairwise HSIC (stateless wrapper).

    Delegates to the :class:`PairwiseHSICRFF` module; the wrapper rebuilds
    the random features on every call (fine for one-shot use in tests). The
    module used inside losses keeps stable per-column feature buffers.
    """
    if n_features < 1:
        raise ValueError("n_features must be positive")
    module = PairwiseHSICRFF(sigma=sigma, n_features=n_features, seed=seed)
    return module(R)


class PairwiseHSICExact(torch.nn.Module):
    def __init__(self, sigma: Optional[float] = None):
        super().__init__()
        self.sigma = sigma

    def forward(self, R: torch.Tensor) -> torch.Tensor:
        return pairwise_hsic_exact(R, self.sigma)


class PairwiseHSICRFF(torch.nn.Module):
    """RFF HSIC with stable, per-column random-feature buffers.

    ``W`` of shape (p, D) and ``b`` of shape (p, D) are generated ONCE from a
    seeded generator on first use (when the column count p becomes known) and
    registered as buffers; they are NOT regenerated on every forward call.
    Each column j gets its own independent features; ``W[j]`` is scaled by
    1/sigma_j each forward pass (via standardizing column j). The 1/n^2
    normalization and the trace trick are unchanged from the exact estimator.
    """

    def __init__(self, sigma: Optional[float] = None, n_features: int = 128,
                 seed: int = 42):
        super().__init__()
        if n_features < 1:
            raise ValueError("n_features must be positive")
        self.sigma = sigma
        self.n_features = n_features
        self.seed = seed
        self.register_buffer("_W", None)  # (p, D), lazily materialized
        self.register_buffer("_b", None)  # (p, D), lazily materialized

    def _ensure_features(self, p: int, device: torch.device) -> None:
        if (self._W is not None and self._W.shape[0] == p
                and self._W.device == device):
            return
        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        W = torch.randn(p, self.n_features, generator=gen, dtype=torch.float32)
        b = torch.rand(p, self.n_features, generator=gen, dtype=torch.float32) * (2 * math.pi)
        self._W = W.to(device)
        self._b = b.to(device)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # None-valued lazy buffers cannot accept tensors through PyTorch's
        # normal loader. Materialize their shapes before restoring a checkpoint.
        for name in ("_W", "_b"):
            key = prefix + name
            if getattr(self, name) is None and key in state_dict:
                setattr(self, name, torch.empty_like(state_dict[key]))
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def forward(self, R: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=R.device.type, enabled=False):
            X, bandwidths = _prepare(R, self.sigma)
            n, p = X.shape
            if p < 2 or n < 2:
                return R.float().sum() * 0.0
            X = X / bandwidths[None, :]          # scale column j by 1/sigma_j
            self._ensure_features(p, R.device)
            W, b = self._W, self._b              # (p, D), (p, D)
            phi = math.sqrt(2.0 / self.n_features) * torch.cos(
                X.T[:, :, None] * W[:, None, :] + b[:, None, :]
            )                                     # (p, n, D)
            H = _centering_matrix(n, R.device, torch.float32)
            psi = torch.einsum("ij,pjd->pid", H, phi)
            grams = torch.bmm(psi, psi.transpose(1, 2))
            total = grams.sum(dim=0)
            return (total.square().sum() - grams.square().sum()) / (n ** 2)
