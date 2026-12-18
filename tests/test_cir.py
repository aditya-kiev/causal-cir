"""Unit tests for the CIR regularizer (losses/cir.py).

Covers the audit's P0 regressions:
  1. Two-view SCM batches give distinct views (identical-views bug).
  2. CIR penalty > 0 with a nonzero gradient on a genuine two-view SCM batch.
  3. Per-column bandwidth => scale equivariance of the penalty.
  4. Gradients flow to the inputs through R.
  5. Exact and RFF estimators agree.
  6. Nonlinear (uncorrelated but dependent) structure is detected by the HSIC
     penalty while the resid_cov decorrelation baseline stays near zero.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from losses.cir import CIRLoss, compute_residuals
from losses.hsic import pairwise_hsic_exact, pairwise_hsic_rff
from baselines.resid_cov import ResidCov
from data.synthetic_scm import get_scm


def _scm_batch(n=16, seed=0):
    """A genuine two-view SCM batch via SCMDataset (new API)."""
    from experiments.train import SCMDataset
    scm = get_scm("confounded", causal_parents=[0, 1])
    ds = SCMDataset(scm, size=n, seed=seed)
    xs1, xs2, ys, ss = zip(*[ds[i] for i in range(n)])
    return torch.stack(xs1), torch.stack(xs2), torch.tensor(ys), torch.tensor(ss)


def test_scm_dataset_views_are_distinct():
    """Regression: SCMDataset must return two DIFFERENT views per sample."""
    x1, x2, y, s = _scm_batch()
    assert x1.shape == x2.shape == (16, 3, 32, 32)
    identical = (x1 == x2).all(dim=(1, 2, 3))
    assert not identical.any(), (
        "SCMDataset returned identical views — CIR is a no-op on this data"
    )
    # y = 1[sum(z_S) > 0] is a binary label; s is the documented dummy 0.
    assert set(y.unique().tolist()) <= {0, 1}
    assert int(s.abs().sum()) == 0


def test_cir_penalty_nonzero_and_gradient_on_scm_batch():
    """CIR > 0 with nonzero gradient on a real two-view SCM batch (P0)."""
    from models.encoder import Encoder
    torch.manual_seed(0)
    x1, x2, _, _ = _scm_batch()
    encoder = Encoder(backbone_name="resnet18", img_size=32, pretrained=False)
    h1, z1 = encoder(x1)
    h2, z2 = encoder(x2)

    loss_fn = CIRLoss(hsic_mode="exact")
    penalty = loss_fn(z1, z2)
    assert torch.isfinite(penalty)
    assert penalty.item() > 1e-6, (
        f"CIR penalty collapsed to {penalty.item():.3e} — views are identical "
        "or residuals vanished"
    )
    assert loss_fn.last_stats["resid_rms"] > 0

    encoder.zero_grad()
    penalty.backward()
    grad_abs = sum(p.grad.abs().sum().item() for p in encoder.parameters()
                   if p.grad is not None)
    assert grad_abs > 0, "no gradient reached the encoder through R"


def test_cir_scale_equivariance():
    """Per-column bandwidth: penalty unchanged when R is scaled by a constant."""
    torch.manual_seed(1)
    h1 = torch.randn(64, 32)
    h2 = torch.randn(64, 32)
    for mode in ("exact", "rff"):
        loss_fn = CIRLoss(hsic_mode=mode)
        base = loss_fn(h1, h2).item()
        scaled = loss_fn(10.0 * h1, 10.0 * h2).item()
        assert abs(base - scaled) / max(abs(base), 1e-12) < 1e-3, (
            f"{mode}: penalty not scale-equivariant: {base} vs {scaled}"
        )


def test_cir_gradients_flow_to_inputs():
    """d(penalty)/d(h1) must be nonzero (R carries the gradient)."""
    torch.manual_seed(2)
    h1 = torch.randn(32, 16, requires_grad=True)
    h2 = torch.randn(32, 16, requires_grad=True)
    penalty = CIRLoss(hsic_mode="exact")(h1, h2)
    penalty.backward()
    assert h1.grad is not None and h1.grad.abs().sum().item() > 0
    assert h2.grad is not None and h2.grad.abs().sum().item() > 0


def test_cir_exact_rff_agree():
    """Exact and RFF penalties must agree on random data."""
    torch.manual_seed(3)
    h1 = torch.randn(128, 16)
    h2 = h1 + 0.1 * torch.randn(128, 16)
    exact = CIRLoss(hsic_mode="exact")(h1, h2).item()
    rff = CIRLoss(hsic_mode="rff", rff_dim=512)(h1, h2).item()
    assert abs(exact - rff) / max(abs(exact), 1e-12) < 0.2, (
        f"exact={exact:.6f} rff={rff:.6f}"
    )


def test_residual_modes():
    """stacked_pm stacks r1 and -r1 (2N rows); single keeps r1 (N rows)."""
    torch.manual_seed(4)
    h1, h2 = torch.randn(8, 4), torch.randn(8, 4)
    stacked = compute_residuals(h1, h2, "stacked_pm")
    single = compute_residuals(h1, h2, "single")
    assert stacked.shape == (16, 4)
    assert single.shape == (8, 4)
    # The stack is antisymmetric: r2 == -r1 (up to float rounding of h_bar).
    assert torch.allclose(stacked[8:], -stacked[:8], atol=1e-6)


def test_nonlinear_dependence_hsic_vs_resid_cov():
    """Uncorrelated-but-dependent columns: HSIC >> shuffle-null, resid_cov ~ equal.

    Construction: k independent pairs (x, x^2 - 1). Within a pair the two
    columns are uncorrelated but dependent; across pairs everything is
    independent. The null reshuffles only the quadratic member of each pair,
    preserving every marginal exactly.

    HSIC (a kernel dependence measure) must see the dependence; the
    resid_cov decorrelation penalty (a linear measure) must not.
    """
    n, k_pairs = 256, 16

    gen = torch.Generator().manual_seed(5)
    cols = []
    for _ in range(k_pairs):
        x = torch.randn(n, generator=gen)
        cols.append(x)
        cols.append(x.pow(2) - 1.0)
    R_dep = torch.stack(cols, dim=1)

    def shuffled(seed: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(seed)
        out = R_dep.clone()
        for j in range(1, R_dep.shape[1], 2):
            out[:, j] = R_dep[torch.randperm(n, generator=g), j]
        return out

    nulls = [shuffled(100 + s) for s in range(3)]

    # CIR sees exactly R: residuals of (R, -R) are (R, -R) in either mode.
    # residual_mode="single" is used here because "stacked_pm" (the paper's
    # [r; -r] stack) duplicates every row up to a sign flip, which leaves a
    # non-vanishing null floor for asymmetric residual marginals (see
    # test_stacked_pm_row_duplication_inflates_null_floor and
    # docs/AUDIT_FIXES.md) and would mask the effect under test.
    hsic = CIRLoss(hsic_mode="exact", residual_mode="single")
    hsic_dep = hsic(R_dep, -R_dep).item()
    hsic_null = [hsic(R, -R).item() for R in nulls]
    hsic_mean_null = sum(hsic_null) / len(hsic_null)
    assert hsic_dep > 1.7 * hsic_mean_null, (
        f"HSIC missed nonlinear dependence: dep={hsic_dep:.6f} "
        f"null={hsic_mean_null:.6f}"
    )

    # resid_cov uses the same residuals but only sees linear correlation.
    def resid_cov_penalty(R):
        # residual_source="encoder" uses (h1, h2) = (R, -R); the NT-Xent term
        # is irrelevant here, so read the isolated penalty from metrics.
        torch.manual_seed(0)
        z1, z2 = torch.randn(n, 8), torch.randn(n, 8)
        _, metrics = ResidCov(residual_source="encoder")(z1, z2, R, -R)
        return metrics["resid_cov_loss"]

    rc_dep = resid_cov_penalty(R_dep)
    rc_null = [resid_cov_penalty(R) for R in nulls]
    rc_mean_null = sum(rc_null) / len(rc_null)
    # Under independence the sum of squared off-diagonal correlations is
    # ~ p(p-1)/n, so the penalty is NOT near zero in absolute terms — what
    # matters is that it does not move when the dependence is introduced.
    assert rc_dep < 1.3 * rc_mean_null, (
        f"resid_cov reacted to nonlinear dependence: dep={rc_dep:.4f} "
        f"null={rc_mean_null:.4f}"
    )
    # ...while HSIC moves by a factor of ~2 on the same data.
    assert hsic_dep / hsic_mean_null > 1.5 * (rc_dep / rc_mean_null)


def test_stacked_pm_row_duplication_inflates_null_floor():
    """CHARACTERIZATION of a known limitation — reported in docs/AUDIT_FIXES.md.

    ``stacked_pm`` builds R = [r1; -r1], so every row appears twice with a
    sign flip. The halves are perfectly dependent and, for asymmetric
    residual marginals, the cross-half kernel block does not center away:
    the NULL value of the penalty stops decreasing with n (a floor), while
    ``single`` (R = r1, i.i.d. rows) keeps the usual O(1/n) bias.

    This pins the current behaviour so any future change to the stacking or
    centering is noticed. It is NOT a claim that the floor is desirable —
    it is a property of the paper's stacking definition, and switching
    ``cir_residual_mode`` to "single" is the available workaround.
    """
    def null_value(n: int, mode: str) -> float:
        gen = torch.Generator().manual_seed(11)
        cols = []
        for j in range(32):
            x = torch.randn(n, generator=gen)
            # Asymmetric marginal: the reflection x -> -x changes its shape.
            cols.append(x if j % 2 == 0 else x.pow(2) - 1.0)
        R = torch.stack(cols, dim=1)
        return CIRLoss(hsic_mode="exact", residual_mode=mode)(R, -R).item()

    stacked_512 = null_value(512, "stacked_pm")
    stacked_1024 = null_value(1024, "stacked_pm")
    single_512 = null_value(512, "single")
    single_1024 = null_value(1024, "single")
    print(f"  stacked: n=512 -> {stacked_512:.4f}, n=1024 -> {stacked_1024:.4f}")
    print(f"  single : n=512 -> {single_512:.4f}, n=1024 -> {single_1024:.4f}")

    assert single_1024 < 0.6 * single_512, (
        f"single-mode null should decay ~1/n: {single_512} -> {single_1024}"
    )
    assert stacked_1024 > 0.7 * stacked_512, (
        f"stacked_pm null floor should NOT decay like 1/n: "
        f"{stacked_512} -> {stacked_1024}"
    )
    assert stacked_1024 > 2.0 * single_1024, (
        f"stacked_pm null floor should dominate the single-mode null at n=1024: "
        f"{stacked_1024} vs {single_1024}"
    )


def test_identical_views_give_zero_penalty():
    """The exact-views failure mode must be detectable: penalty == 0."""
    torch.manual_seed(6)
    h = torch.randn(32, 16)
    penalty = CIRLoss(hsic_mode="exact")(h, h).item()
    assert penalty < 1e-8, f"identical views should give ~0 penalty, got {penalty}"
