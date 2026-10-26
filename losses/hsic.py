"""Pairwise-coordinate HSIC estimators used by CIR.

The median heuristic is deliberately *per coordinate*. CIR operates on
columns of the residual matrix, so a row-wise p-dimensional distance silently
over-smooths its one-dimensional kernels.
"""

from typing import Optional
import math
import torch


def _centering_matrix(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.eye(n, device=device, dtype=dtype) - torch.full(
        (n, n), 1.0 / n, device=device, dtype=dtype
    )


def biased_hsic_vstat(K: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
    """Biased HSIC V-statistic, ``tr(K H L H) / n**2``."""
    H = _centering_matrix(K.shape[0], K.device, K.dtype)
    return torch.trace(K @ H @ L @ H) / (K.shape[0] ** 2)


def _coordinate_bandwidths(R: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Detached per-column medians and a mask for non-collapsed columns."""
    R32 = R.detach().float()
    n = R32.shape[0]
    if n < 2:
        return (torch.ones(R32.shape[1], device=R.device),
                torch.zeros(R32.shape[1], dtype=torch.bool, device=R.device))
    pairs = torch.triu_indices(n, n, offset=1, device=R.device)
    distances = (R32[pairs[0]] - R32[pairs[1]]).abs()
    sigma = distances.median(dim=0).values
    valid = sigma > 0
    return sigma.clamp_min(1e-8), valid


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
        kernels = torch.stack([_rbf_kernel_1d(X[:, j], bandwidths[j]) for j in range(p)])
        H = _centering_matrix(n, R.device, torch.float32)
        centered = kernels @ H
        scores = torch.einsum("jab,kba->jk", centered, centered)
        return (scores.sum() - scores.trace()) / (n ** 2)


def pairwise_hsic_rff(R: torch.Tensor, sigma: Optional[float] = None,
                      n_features: int = 128) -> torch.Tensor:
    """RFF approximation to pairwise HSIC using unit-bandwidth features.

    Coordinates are standardized by their own bandwidth before a shared RFF
    map is used. This retains coordinate-order invariance without assuming a
    shared data bandwidth.
    """
    if n_features < 1:
        raise ValueError("n_features must be positive")
    with torch.autocast(device_type=R.device.type, enabled=False):
        X, bandwidths = _prepare(R, sigma)
        n, p = X.shape
        if p < 2 or n < 2:
            return R.float().sum() * 0.0
        X = X / bandwidths[None, :]
        gen = torch.Generator(device=R.device).manual_seed(42)
        W = torch.randn(n_features, device=R.device, generator=gen, dtype=torch.float32)
        b = torch.rand(n_features, device=R.device, generator=gen, dtype=torch.float32) * (2 * math.pi)
        phi = math.sqrt(2.0 / n_features) * torch.cos(X.T[:, :, None] * W[None, None, :] + b)
        H = _centering_matrix(n, R.device, torch.float32)
        psi = torch.einsum("ij,pjd->pid", H, phi)
        grams = torch.bmm(psi, psi.transpose(1, 2))
        total = grams.sum(dim=0)
        return (total.square().sum() - grams.square().sum()) / (n ** 2)


class PairwiseHSICExact(torch.nn.Module):
    def __init__(self, sigma: Optional[float] = None):
        super().__init__()
        self.sigma = sigma

    def forward(self, R: torch.Tensor) -> torch.Tensor:
        return pairwise_hsic_exact(R, self.sigma)


class PairwiseHSICRFF(torch.nn.Module):
    def __init__(self, sigma: Optional[float] = None, n_features: int = 128):
        super().__init__()
        self.sigma = sigma
        self.n_features = n_features

    def forward(self, R: torch.Tensor) -> torch.Tensor:
        return pairwise_hsic_rff(R, self.sigma, self.n_features)
