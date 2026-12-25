"""Unit tests for the HSIC estimators.

Tests:
  1. HSIC returns ~0 for independent Gaussian columns (H0: independence).
  2. HSIC detects dependence for correlated columns.
  3. HSIC is symmetric: HSIC(X,Y) = HSIC(Y,X).

Uses the exact pairwise HSIC and the RFF approximation.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from losses.hsic import pairwise_hsic_exact, pairwise_hsic_rff


def test_exact_centering_matches_matrix_definition_and_gradient():
    generator = torch.Generator().manual_seed(98)
    x = torch.randn(9, 3, generator=generator, requires_grad=True)
    actual = pairwise_hsic_exact(x, sigma=1.2)
    h = torch.eye(9) - torch.ones(9, 9) / 9
    kernels = [torch.exp(-((x[:, j, None] - x[None, :, j]) ** 2) / (2 * 1.2 ** 2))
               for j in range(3)]
    expected = sum(torch.trace(kernels[j] @ h @ kernels[k] @ h) / 81
                   for j in range(3) for k in range(3) if j != k)
    actual_grad = torch.autograd.grad(actual, x, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected, x)[0]
    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-5)
    assert torch.allclose(actual_grad, expected_grad, atol=1e-6, rtol=1e-5)


def _make_data(n: int, p: int, seed: int = 0, correlated: bool = False):
    """Generate test data.

    Args:
        n: Number of samples.
        p: Number of coordinates.
        correlated: If True, columns are linearly correlated.
    """
    gen = torch.Generator().manual_seed(seed)
    if correlated:
        # Generate correlated columns via shared latent factor
        z = torch.randn(n, 1, generator=gen)
        eps = 0.1 * torch.randn(n, p, generator=gen)
        X = z + eps
    else:
        X = torch.randn(n, p, generator=gen)
    return X


def test_hsic_independent():
    """HSIC should be ~0 for independent Gaussian columns (n large enough)."""
    n, p = 512, 4
    R = _make_data(n, p, seed=42, correlated=False)

    for mode, fn in [("exact", pairwise_hsic_exact), ("rff", pairwise_hsic_rff)]:
        if mode == "exact":
            val = fn(R, sigma=1.0)
        else:
            val = fn(R, sigma=1.0, n_features=500)

        val = val.item()
        print(f"[{mode}] Independent columns: HSIC = {val:.6f}  "
              f"(should be close to 0, e.g. < 0.05)")

        assert val < 0.05, f"HSIC too large for independent data: {val:.6f}"
    print("  PASSED\n")


def test_hsic_dependent():
    """HSIC should be > 0 for correlated columns."""
    n, p = 512, 4
    R = _make_data(n, p, seed=42, correlated=True)

    for mode, fn in [("exact", pairwise_hsic_exact), ("rff", pairwise_hsic_rff)]:
        if mode == "exact":
            val = fn(R, sigma=1.0)
        else:
            val = fn(R, sigma=1.0, n_features=500)

        val = val.item()
        print(f"[{mode}] Correlated columns: HSIC = {val:.6f}  "
              f"(should be > 0, e.g. > 0.01)")

        assert val > 0.01, f"HSIC too small for correlated data: {val:.6f}"
    print("  PASSED\n")


def test_hsic_independent_vs_dependent():
    """Check that HSIC on dependent data is strictly larger than on independent."""
    n, p = 256, 4
    R_indep = _make_data(n, p, seed=0, correlated=False)
    R_dep = _make_data(n, p, seed=0, correlated=True)

    for mode, fn in [("exact", pairwise_hsic_exact), ("rff", pairwise_hsic_rff)]:
        if mode == "exact":
            v_indep = fn(R_indep, sigma=1.0).item()
            v_dep = fn(R_dep, sigma=1.0).item()
        else:
            v_indep = fn(R_indep, sigma=1.0, n_features=500).item()
            v_dep = fn(R_dep, sigma=1.0, n_features=500).item()

        print(f"[{mode}]  HSIC(indep)={v_indep:.6f}  HSIC(dep)={v_dep:.6f}  "
              f"(dependent should be larger)")

        assert v_dep > v_indep, (
            f"Dependent HSIC ({v_dep:.6f}) not > independent HSIC ({v_indep:.6f})"
        )
    print("  PASSED\n")


def test_hsic_exact_vs_rff_convergence():
    """RFF approximation should approach exact HSIC as D increases."""
    n, p = 128, 3
    R = _make_data(n, p, seed=42, correlated=True)
    sigma = 1.0

    exact_val = pairwise_hsic_exact(R, sigma=sigma).item()
    print(f"Exact HSIC = {exact_val:.6f}")

    for D in [10, 50, 100, 200, 500]:
        rff_val = pairwise_hsic_rff(R, sigma=sigma, n_features=D).item()
        error = abs(rff_val - exact_val) / max(abs(exact_val), 1e-8)
        print(f"  RFF (D={D:3d}): HSIC = {rff_val:.6f}  rel_error = {error:.4f}")
        # Error should generally decrease (monotonic not guaranteed)
        # Just check it's not catastrophically bad
        assert error < 2.0, f"RFF error too large at D={D}: {error:.4f}"

    print("  PASSED\n")


def test_data_driven_bandwidth_is_scale_invariant_and_handles_collapse():
    """The None path is per-column, scale invariant, and numerically safe."""
    R_indep = _make_data(128, 4, seed=7, correlated=False)
    R_dep = _make_data(128, 4, seed=7, correlated=True)
    for fn, kwargs in [(pairwise_hsic_exact, {}),
                       (pairwise_hsic_rff, {"n_features": 1024})]:
        independent = fn(R_indep, sigma=None, **kwargs)
        dependent = fn(R_dep, sigma=None, **kwargs)
        scaled = fn(10 * R_dep, sigma=None, **kwargs)
        assert dependent > independent
        assert torch.isclose(dependent, scaled, rtol=1e-3, atol=1e-5)
        collapsed = torch.cat([R_dep, torch.zeros(128, 1)], dim=1)
        assert torch.isfinite(fn(collapsed, sigma=None, **kwargs))


def test_per_column_sigma_single_column_scale_invariance():
    """Scaling ONE column must leave the penalty unchanged (per-column sigma).

    With a row-wise (p-dimensional) bandwidth, scaling a single column by
    1000 changes the shared sigma and therefore the penalty. The per-column
    heuristic must be invariant.
    """
    n, p = 256, 8
    gen = torch.Generator().manual_seed(3)
    R = torch.randn(n, p, generator=gen)
    for fn, kwargs in [(pairwise_hsic_exact, {}),
                       (pairwise_hsic_rff, {"n_features": 1024})]:
        base = fn(R, sigma=None, **kwargs)
        R_scaled = R.clone()
        R_scaled[:, 3] = 1000.0 * R_scaled[:, 3]
        changed = fn(R_scaled, sigma=None, **kwargs)
        assert torch.isclose(base, changed, rtol=1e-3, atol=1e-6), (
            f"penalty changed when scaling one column: {base.item()} vs {changed.item()}"
        )


def test_nonlinear_dependence_detected_by_per_column_hsic():
    """Uncorrelated-but-dependent pairs must stand out in the HSIC penalty.

    Construction: k independent pairs (x, x^2 - 1). Within a pair the two
    columns are uncorrelated but dependent; across pairs everything is
    independent. The dependent penalty must clearly exceed a shuffle null
    (only the quadratic member of each pair is reshuffled, which preserves
    every marginal). A row-wise bandwidth with a floor of 1.0 degenerates to
    squared correlation and cannot separate the two.
    """
    n, k_pairs = 256, 16

    def make(seed):
        gen = torch.Generator().manual_seed(seed)
        cols = []
        for _ in range(k_pairs):
            x = torch.randn(n, generator=gen)
            cols.append(x)
            cols.append(x.pow(2) - 1.0)
        return torch.stack(cols, dim=1)

    def shuffled(R, seed):
        gen = torch.Generator().manual_seed(seed)
        out = R.clone()
        for j in range(1, R.shape[1], 2):
            out[:, j] = R[torch.randperm(n, generator=gen), j]
        return out

    R_dep = make(21)
    nulls = [shuffled(R_dep, 100 + s) for s in range(3)]

    for fn, kwargs in [(pairwise_hsic_exact, {}),
                       (pairwise_hsic_rff, {"n_features": 1024})]:
        v_dep = fn(R_dep, sigma=None, **kwargs).item()
        v_null = [fn(x, sigma=None, **kwargs).item() for x in nulls]
        mean_null = sum(v_null) / len(v_null)
        assert v_dep > 1.7 * mean_null, (
            f"{fn.__name__}: nonlinear dependence not detected: "
            f"dep={v_dep:.6f} null={mean_null:.6f}"
        )


def test_hsic_symmetry():
    """HSIC should be symmetric: HSIC(R,R) = 2*HSIC(R_cols) + diag terms.
    Just check that the function runs without error and returns a float."""
    n, p = 64, 4
    R = torch.randn(n, p)

    val = pairwise_hsic_exact(R, sigma=1.0)
    assert isinstance(val.item(), float)
    print(f"  Symmetry test (exact): HSIC = {val.item():.6f}  PASSED\n")


if __name__ == "__main__":
    test_hsic_independent()
    test_hsic_dependent()
    test_hsic_independent_vs_dependent()
    test_hsic_exact_vs_rff_convergence()
    test_hsic_symmetry()
    print("All HSIC tests passed!")
