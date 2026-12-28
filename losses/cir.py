"""CIR: paired-view residual independence regularization.

The ordered-pair penalty is:

  R_CIR(R) = sum_{j != k} HSIC(R[:,j], R[:,k])

where R is the matrix of stacked residuals from paired views.
The sum is over distinct coordinate columns, not rows. Subtracting views does not establish conditional independence.

Algorithm per batch:
  1. Two augmented views X1, X2 -> encoder -> projection -> h1, h2.
  2. Per-pair mean: h_bar = (h1 + h2) / 2.
  3. Residuals: r1 = h1 - h_bar, r2 = h2 - h_bar (exactly -r1).
  4. Residual matrix R (config ``residual_mode`` / ``cir_residual_mode``):
       - "stacked_pm" (default, paper definition): R = [r1; r2] of shape (2N, p).
       - "single": R = r1 of shape (N, p) — N unique rows.
  5. R_CIR = sum_{j != k} HSIC(R[:,j], R[:,k]).

Numerics: inputs are cast to fp32 and the HSIC computation runs inside a
disabled-autocast region so AMP (bf16/fp16 activations) cannot corrupt the
kernel bandwidths or the trace trick.

Monitoring: ``last_stats`` exposes resid_rms, mean_abs_offdiag_corr and
sigma_median from the most recent forward so training can detect the
"residuals collapse to zero" failure mode.

Total loss = L_NT-Xent + lambda * R_CIR.
"""

import torch
from typing import Optional
from .hsic import PairwiseHSICExact, PairwiseHSICRFF, _coordinate_bandwidths

RESIDUAL_MODES = ("stacked_pm", "single")


def compute_residuals(
    h1: torch.Tensor, h2: torch.Tensor, residual_mode: str = "stacked_pm"
) -> torch.Tensor:
    """Build the residual matrix R from a paired batch.

    r1 = h1 - h_bar, r2 = h2 - h_bar = -r1 (the stack is exactly antisymmetric).
    """
    if residual_mode not in RESIDUAL_MODES:
        raise ValueError(
            f"residual_mode must be one of {list(RESIDUAL_MODES)}, got '{residual_mode}'"
        )
    h_bar = (h1 + h2) / 2.0
    r1 = h1 - h_bar
    if residual_mode == "single":
        return r1
    r2 = h2 - h_bar
    return torch.cat([r1, r2], dim=0)


@torch.no_grad()
def residual_stats(R: torch.Tensor, sigma: Optional[float] = None) -> dict:
    """Diagnostics for the residual matrix of the most recent forward.

    Returns:
      - resid_rms: RMS of the residuals (collapses to 0 if the two views
        become identical — the identical-views failure mode).
      - mean_abs_offdiag_corr: mean |corr| over off-diagonal column pairs of R.
      - sigma_median: median per-column bandwidth used (data-driven or fixed).
    """
    R32 = R.detach().float()
    n, p = R32.shape
    rms = R32.pow(2).mean().sqrt().item()
    if sigma is not None:
        sigma_median = float(sigma)
    else:
        bandwidths, valid = _coordinate_bandwidths(R32)
        sigma_median = float(bandwidths[valid].median().item()) if valid.any() else 0.0
    if n > 1 and p > 1:
        X = R32 - R32.mean(dim=0, keepdim=True)
        std = X.std(dim=0, unbiased=False).clamp_min(1e-12)
        C = (X / std).T @ (X / std) / n
        off = ~torch.eye(p, dtype=torch.bool, device=R.device)
        mean_abs_offdiag_corr = C[off].abs().mean().item()
    else:
        mean_abs_offdiag_corr = 0.0
    return {
        "resid_rms": rms,
        "mean_abs_offdiag_corr": mean_abs_offdiag_corr,
        "sigma_median": sigma_median,
    }


class CIRLoss(torch.nn.Module):
    """CIR regularizer: sum_{j != k} HSIC on coordinate-columns of residuals.

    Args:
        hsic_mode: 'exact' (biased V-stat) or 'rff' (Random Fourier Features).
        hsic_sigma: RBF kernel bandwidth. None = per-column median heuristic.
        rff_dim: Number of random features (only used when hsic_mode='rff').
        residual_mode: 'stacked_pm' (paper: [r1; -r1]) or 'single' (r1 only).
    """

    def __init__(
        self,
        hsic_mode: str = "rff",
        hsic_sigma: Optional[float] = None,
        rff_dim: int = 128,
        residual_mode: str = "stacked_pm",
    ):
        super().__init__()
        if residual_mode not in RESIDUAL_MODES:
            raise ValueError(
                f"residual_mode must be one of {list(RESIDUAL_MODES)}, "
                f"got '{residual_mode}'"
            )
        self.hsic_mode = hsic_mode
        self.residual_mode = residual_mode
        if hsic_mode == "exact":
            self._hsic_fn = PairwiseHSICExact(sigma=hsic_sigma)
        elif hsic_mode == "rff":
            self._hsic_fn = PairwiseHSICRFF(sigma=hsic_sigma, n_features=rff_dim)
        else:
            raise ValueError(f"Unknown hsic_mode '{hsic_mode}'. Choose 'exact' or 'rff'.")
        self._last_stats: dict = {}

    @property
    def last_stats(self) -> dict:
        """Diagnostics from the most recent forward (see residual_stats)."""
        return dict(self._last_stats)

    def forward(self, h1: torch.Tensor, h2: torch.Tensor) -> torch.Tensor:
        """Compute R_CIR regularizer.

        Args:
            h1: Projected embeddings from first view, (N, p).
            h2: Projected embeddings from second view, (N, p).

        Returns:
            Scalar CIR penalty.
        """
        h1 = h1.float()
        h2 = h2.float()
        # AMP-safe: never let autocast halve the precision of the HSIC math.
        with torch.autocast(device_type="cuda", enabled=False):
            R = compute_residuals(h1, h2, self.residual_mode)
            penalty = self._hsic_fn(R)
            with torch.no_grad():
                fixed_sigma = getattr(self._hsic_fn, "sigma", None)
                self._last_stats = residual_stats(R, sigma=fixed_sigma)
        return penalty
