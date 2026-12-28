"""Paired-view prediction and residual-dependence baseline.

The legacy CIRCE class name is retained for configuration compatibility.
This is not the published CIRCE conditional-independence method.
"""

import torch
import torch.nn.functional as F
import torch.nn as nn
from losses.hsic import PairwiseHSICExact


class _ConditionalMeanMLP(nn.Module):
    """Small MLP that estimates E[z1 | z2] or E[z2 | z1]."""

    def __init__(self, dim: int, hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x):
        return self.net(x)


class CIRCE(nn.Module):
    """Paired prediction residual regularizer (legacy API name).

    Trains a conditional mean MLP jointly (via MSE) and penalizes
    residual dependence via pairwise-coordinate HSIC (same as CIR core).

    Args:
        hsic_lambda: Weight of HSIC regularization on residuals.
        hsic_sigma: RBF bandwidth for HSIC.
    """

    def __init__(self, dim: int = 128, hsic_lambda: float = 0.05, hsic_sigma: float = None):
        super().__init__()
        self.hsic_lambda = hsic_lambda
        self.hsic = PairwiseHSICExact(sigma=hsic_sigma)
        self.cond_mean = _ConditionalMeanMLP(dim)

    def forward(self, z1, z2, h1=None, h2=None):
        """Paired prediction residual regularization.

        Returns (loss, metrics_dict). The contrastive loss must be added externally.
        """

        z1_pred = self.cond_mean(z2)
        z2_pred = self.cond_mean(z1)

        # MSE trains the conditional mean
        mse_loss = F.mse_loss(z1_pred, z1) + F.mse_loss(z2_pred, z2)

        # Pairwise-coordinate HSIC on residuals (same as CIR), fp32 and
        # AMP-safe (see losses/hsic.py).
        with torch.autocast(device_type="cuda", enabled=False):
            r1 = (z1 - z1_pred).float()
            r2 = (z2 - z2_pred).float()
            R = torch.cat([r1, r2], dim=0)
            hsic_val = self.hsic(R)

        total = mse_loss + self.hsic_lambda * hsic_val

        return total, {
            "circe_mse": mse_loss.item(),
            "circe_hsic": hsic_val.item(),
            "circe_loss": total.item(),
        }
