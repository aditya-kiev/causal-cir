"""Residual decorrelation baseline (ablation-ladder rung).

Total loss = L_NT-Xent + lambda * penalty, where the penalty is the sum of
squared off-diagonal entries of the correlation matrix of the stacked
residuals R — the SAME residuals CIR regularizes (r1 = h1 - h_bar,
R = [r1; -r1] by default).

Purpose: isolate the contribution of the kernel HSIC term. If CIR does not
beat resid_cov, the kernel machinery adds nothing beyond decorrelation.

Numerics follow losses/cir.py: fp32 inputs, disabled-autocast region,
monitoring stats via ``last_stats``.
"""

import torch
import torch.nn as nn

from losses.ntxent import NTXentLoss
from losses.cir import compute_residuals, residual_stats, RESIDUAL_MODES


class ResidCov(nn.Module):
    """NT-Xent + squared off-diagonal residual correlation penalty.

    Args:
        temperature: NT-Xent temperature.
        hsic_lambda: Weight of the decorrelation penalty.
        residual_mode: 'stacked_pm' (paper: [r1; -r1]) or 'single' (r1 only).
        residual_source: 'projection' (z) or 'encoder' (h) — which paired
            representations form the residuals (mirrors ``cir_on``).
    """

    def __init__(
        self,
        temperature: float = 0.1,
        hsic_lambda: float = 0.05,
        residual_mode: str = "stacked_pm",
        residual_source: str = "projection",
    ):
        super().__init__()
        if residual_mode not in RESIDUAL_MODES:
            raise ValueError(
                f"residual_mode must be one of {list(RESIDUAL_MODES)}, "
                f"got '{residual_mode}'"
            )
        if residual_source not in ("projection", "encoder"):
            raise ValueError(
                f"residual_source must be 'projection' or 'encoder', got '{residual_source}'"
            )
        self.contrastive = NTXentLoss(temperature=temperature)
        self.hsic_lambda = hsic_lambda
        self.residual_mode = residual_mode
        self.residual_source = residual_source
        self._last_stats: dict = {}

    @property
    def last_stats(self) -> dict:
        """Diagnostics from the most recent forward (see residual_stats)."""
        return dict(self._last_stats)

    def _penalty(self, R: torch.Tensor) -> torch.Tensor:
        """Sum of squared off-diagonal entries of R's correlation matrix."""
        n, p = R.shape
        if n < 2 or p < 2:
            return R.sum() * 0.0
        X = R - R.mean(dim=0, keepdim=True)
        std = X.std(dim=0, unbiased=False).clamp_min(1e-12)
        C = (X / std).T @ (X / std) / n  # correlation matrix, diag = 1
        off = ~torch.eye(p, dtype=torch.bool, device=R.device)
        return C[off].pow(2).sum()

    def forward(self, z1, z2, h1=None, h2=None):
        """Returns (loss, metrics_dict)."""
        c_loss = self.contrastive(z1, z2)
        z1, z2 = z1.float(), z2.float()
        with torch.autocast(device_type="cuda", enabled=False):
            if self.residual_source == "encoder" and h1 is not None and h2 is not None:
                base1, base2 = h1.float(), h2.float()
            else:
                base1, base2 = z1, z2
            R = compute_residuals(base1, base2, self.residual_mode)
            penalty = self._penalty(R)
            with torch.no_grad():
                self._last_stats = residual_stats(R)
        total = c_loss + self.hsic_lambda * penalty
        return total, {
            "contrastive_loss": c_loss.item(),
            "resid_cov_loss": penalty.item(),
            "total_loss": total.item(),
        }
