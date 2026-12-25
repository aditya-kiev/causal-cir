"""Unit tests for the RFF approximation of HSIC.

Tests:
  1. RFF converges to exact HSIC as D increases.
  2. RFF correctly distinguishes independent vs. dependent coordinates.
  3. RFF is permutation-equivariant up to its Monte-Carlo error.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from losses.hsic import pairwise_hsic_exact, pairwise_hsic_rff


def test_lazy_rff_features_round_trip_into_fresh_module():
    from losses.hsic import PairwiseHSICRFF
    x = torch.randn(16, 4)
    original = PairwiseHSICRFF(n_features=32)
    expected = original(x)
    restored = PairwiseHSICRFF(n_features=32)
    restored.load_state_dict(original.state_dict())
    assert torch.equal(restored._W, original._W)
    assert torch.equal(restored._b, original._b)
    assert torch.allclose(restored(x), expected)


def test_rff_convergence():
    """As D grows, RFF HSIC should approach exact HSIC."""
    n, p = 64, 3
    gen = torch.Generator().manual_seed(42)
    # Correlated data
    z = torch.randn(n, 1, generator=gen)
    eps = 0.3 * torch.randn(n, p, generator=gen)
    R = z + eps

    sigma = 1.0
    exact_val = pairwise_hsic_exact(R, sigma=sigma).item()

    results = {}
    for D in [10, 50, 100, 200, 500, 1000]:
        rff_val = pairwise_hsic_rff(R, sigma=sigma, n_features=D).item()
        results[D] = rff_val
        rel_err = abs(rff_val - exact_val) / max(abs(exact_val), 1e-8)
        print(f"  D={D:4d}  RFF={rff_val:.6f}  Exact={exact_val:.6f}  RelErr={rel_err:.4f}")

    # Check that with large D, RFF is within 20% of exact
    final_err = abs(results[1000] - exact_val) / max(abs(exact_val), 1e-8)
    assert final_err < 0.2, (
        f"RFF at D=1000 not close to exact: rel_err={final_err:.4f}"
    )
    print("  PASSED: RFF converges to exact HSIC with increasing D\n")


def test_rff_detects_dependence():
    """RFF should report larger values for dependent vs independent columns."""
    n, p = 256, 4
    sigma = 1.0

    # Independent
    R_indep = torch.randn(n, p)
    # Dependent
    z = torch.randn(n, 1)
    R_dep = z + 0.1 * torch.randn(n, p)

    for D in [50, 200]:
        v_indep = pairwise_hsic_rff(R_indep, sigma=sigma, n_features=D).item()
        v_dep = pairwise_hsic_rff(R_dep, sigma=sigma, n_features=D).item()
        print(f"  D={D}: HSIC(indep)={v_indep:.6f}  HSIC(dep)={v_dep:.6f}")
        assert v_dep > v_indep, f"RFF failed to detect dependence at D={D}"
    print("  PASSED: RFF detects dependence\n")


def test_rff_symmetry():
    """Column-permutation behaviour of the pairwise HSIC estimators.

    The exact estimator is mathematically permutation invariant; fp32
    reductions can differ by roundoff when the summation order changes.

    The RFF estimator draws an independent feature bank per column
    (``W`` of shape (p, D)), so a permutation re-assigns those draws: at
    finite D the value moves by the estimator's own Monte-Carlo noise, of
    order D^{-1/2}. It must therefore agree with the permutation-invariant
    exact value and with the permuted-column value *statistically*, not
    bitwise. (Bitwise symmetry would require a single shared feature bank
    across columns, which would change the RFF algebra — out of scope.)
    """
    n, p = 64, 4
    sigma = 1.0
    gen = torch.Generator().manual_seed(0)
    R = torch.randn(n, p, generator=gen)
    perm = [2, 0, 3, 1]

    exact1 = pairwise_hsic_exact(R, sigma=sigma).item()
    exact2 = pairwise_hsic_exact(R[:, perm], sigma=sigma).item()
    assert abs(exact1 - exact2) < 1e-6, (
        f"exact HSIC changed beyond fp32 roundoff: {exact1} vs {exact2}"
    )

    D = 1024
    val1 = pairwise_hsic_rff(R, sigma=sigma, n_features=D).item()
    val2 = pairwise_hsic_rff(R[:, perm], sigma=sigma, n_features=D).item()
    # Deterministic for a fixed seed: same call, same features.
    assert pairwise_hsic_rff(R, sigma=sigma, n_features=D).item() == val1

    perm_diff = abs(val1 - val2) / max(abs(exact1), 1e-12)
    approx_err = max(abs(val1 - exact1), abs(val2 - exact1)) / max(abs(exact1), 1e-12)
    print(f"  exact={exact1:.6f}  rff(orig)={val1:.6f}  rff(perm)={val2:.6f}  "
          f"perm_diff={perm_diff:.4f}  approx_err={approx_err:.4f}")
    assert perm_diff < 0.05, (
        f"RFF moved too far under column permutation (D={D}): {perm_diff:.4f}"
    )
    assert approx_err < 0.15, (
        f"RFF does not track the exact value at D={D}: {approx_err:.4f}"
    )
    print("  PASSED: exact is permutation invariant, RFF agrees statistically\n")


if __name__ == "__main__":
    test_rff_convergence()
    test_rff_detects_dependence()
    test_rff_symmetry()
    print("All RFF tests passed!")
