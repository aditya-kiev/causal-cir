"""Group D tests: ColoredMNIST tint determinism (D1) and environments (D2).

D1: the spurious tint for a given (seed, split, index) must be deterministic
and reproducible — independent of access order, DataLoader workers, or
process boundaries — and must come from a fixed, documented tint table.

D2: the train / test-correlated / test-uncorrelated environments must be
explicitly described with distinct seeds and documented p_corr values.

Pure tests (no dataset) run unconditionally; tests that construct a real
ColoredMNIST are gated behind RUN_DATA_TESTS=1 so the ordinary suite stays
offline (same pattern as tests/test_colored_mnist.py).
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.colored_mnist import (
    ColoredMNIST,
    ENVIRONMENTS,
    SPLIT_SEED_OFFSETS,
    TINT_COLORS,
    assign_spurious_labels,
    environment_kwargs,
)

DATA_ROOT = str(Path(__file__).resolve().parent.parent / "data")

# Dataset-backed tests need the local MNIST cache (construction raises
# RuntimeError without it); never turn a missing dataset into a download.
requires_mnist = pytest.mark.skipif(
    os.environ.get("RUN_DATA_TESTS") != "1",
    reason="requires local MNIST cache; set RUN_DATA_TESTS=1",
)


# --------------------------------------------------------------------------
# D1 — fixed tint table (pure, no dataset)
# --------------------------------------------------------------------------

def test_tint_table_is_fixed_and_distinct():
    """The tint set is a constant 10x3 table with one distinct color per label."""
    assert tuple(TINT_COLORS.shape) == (10, 3)
    assert TINT_COLORS.dtype == torch.float32
    assert float(TINT_COLORS.min()) >= 0.0
    assert float(TINT_COLORS.max()) <= 1.0
    # All 10 spurious labels map to visibly different colors.
    rows = [tuple(row.tolist()) for row in TINT_COLORS]
    assert len(set(rows)) == 10, "tint colors are not distinct"
    # No RNG anywhere: rebuilding the table reproduces it bit-for-bit.
    from data.colored_mnist import _build_tint_table
    assert torch.equal(_build_tint_table(), TINT_COLORS)


def test_tint_table_spot_values():
    """Pin a few hue-wheel rows so silent table edits are caught."""
    # digit 0 -> hue 0.0 -> pure red; digit 5 -> hue 0.5 -> green+blue
    assert torch.equal(TINT_COLORS[0], torch.tensor([1.0, 0.0, 0.0]))
    assert torch.equal(TINT_COLORS[5], torch.tensor([0.0, 1.0, 1.0]))
    # Every tint keeps at least one full-intensity channel, so the digit
    # structure survives the multiply (the tint never destroys the image).
    assert torch.all(TINT_COLORS.max(dim=1).values == 1.0)


# --------------------------------------------------------------------------
# D1 — deterministic assignment (pure, no dataset)
# --------------------------------------------------------------------------

def _synthetic_labels(n=1000):
    return np.tile(np.arange(10), n // 10)


def test_assign_spurious_labels_deterministic():
    """Same (seed, labels, p_corr) -> identical assignment, every time."""
    labels = _synthetic_labels()
    a = assign_spurious_labels(labels, p_corr=0.9, seed=42)
    b = assign_spurious_labels(labels, p_corr=0.9, seed=42)
    assert a.dtype == np.int64
    assert a.shape == labels.shape
    assert np.array_equal(a, b)
    assert a.min() >= 0 and a.max() < 10
    # A different seed must (deterministically, for these fixed seeds) give a
    # different assignment — otherwise the seed would be inert.
    c = assign_spurious_labels(labels, p_corr=0.9, seed=43)
    assert not np.array_equal(a, c)


def test_assign_spurious_labels_respects_p_corr():
    """Empirical P(spurious == label) tracks p_corr (plus uniform-resample term)."""
    labels = _synthetic_labels(n=20000)

    # p_corr = 1.0: every sample gets its class-default tint, exactly.
    all_corr = assign_spurious_labels(labels, p_corr=1.0, seed=0)
    assert np.array_equal(all_corr, labels)

    # p_corr = 0.9: match rate ~= 0.9 + 0.1/10 = 0.91.
    corr = assign_spurious_labels(labels, p_corr=0.9, seed=0)
    rate = float((corr == labels).mean())
    assert abs(rate - 0.91) < 0.02, f"match rate {rate} off from 0.91"

    # p_corr = 0.0: match rate ~= 1/10 (uniform random tint still hits 1/10).
    anti = assign_spurious_labels(labels, p_corr=0.0, seed=0)
    rate0 = float((anti == labels).mean())
    assert abs(rate0 - 0.1) < 0.02, f"match rate {rate0} off from 0.1"


def test_assign_spurious_labels_rejects_invalid_p_corr():
    with pytest.raises(ValueError):
        assign_spurious_labels([0, 1], p_corr=-0.1, seed=0)
    with pytest.raises(ValueError):
        assign_spurious_labels([0, 1], p_corr=1.5, seed=0)


def test_anti_environment_has_no_label_tint_matches(monkeypatch):
    import data.colored_mnist as module

    class FakeMNIST:
        def __init__(self, **kwargs):
            self.targets = torch.tensor(_synthetic_labels(1000))

        def __len__(self):
            return len(self.targets)

    monkeypatch.setattr(module, "MNIST", FakeMNIST)
    a = ColoredMNIST(split="test", p_corr=0.0, seed=7, download=False, mode="anti")
    b = ColoredMNIST(split="test", p_corr=0.0, seed=7, download=False, mode="anti")
    assert np.array_equal(a.spurious_labels, b.spurious_labels)
    assert np.all(a.spurious_labels != a._mnist.targets.numpy())
    with pytest.raises(ValueError, match="mode"):
        ColoredMNIST(split="test", download=False, mode="invalid")


# --------------------------------------------------------------------------
# D2 — environment structure (pure, no dataset)
# --------------------------------------------------------------------------

def test_environments_are_explicit_and_distinct():
    """train / test_correlated / test_uncorrelated with distinct seeds."""
    assert set(ENVIRONMENTS) == {"train", "test_correlated", "test_uncorrelated"}

    train = ENVIRONMENTS["train"]
    corr = ENVIRONMENTS["test_correlated"]
    uncorr = ENVIRONMENTS["test_uncorrelated"]

    assert train.split == "train"
    assert corr.split == "test" and uncorr.split == "test"

    # p_corr: train and correlated test share it; uncorrelated flips it.
    assert train.p_corr(0.9) == 0.9
    assert corr.p_corr(0.9) == 0.9
    assert uncorr.p_corr(0.9) == 0.0

    # Distinct, documented seed offsets (the seed/train.py protocol).
    offsets = [train.seed_offset, corr.seed_offset, uncorr.seed_offset]
    assert offsets == [0, 1, 2]
    assert len(set(offsets)) == 3


def test_environment_kwargs_reproduce_train_protocol():
    """environment_kwargs matches how experiments/train.py builds the loaders."""
    base = dict(seed=0, p_corr=0.9, root="./data", download=True)

    assert environment_kwargs("train", **base) == {
        "root": "./data", "split": "train", "p_corr": 0.9, "seed": 0,
        "download": True,
    }
    assert environment_kwargs("test_correlated", **base) == {
        "root": "./data", "split": "test", "p_corr": 0.9, "seed": 1,
        "download": True,
    }
    assert environment_kwargs("test_uncorrelated", **base) == {
        "root": "./data", "split": "test", "p_corr": 0.0, "seed": 2,
        "download": True,
    }
    with pytest.raises(KeyError):
        environment_kwargs("nope", **base)


def test_split_seed_offsets_are_distinct():
    """train and test derive different effective seeds from one base seed."""
    assert SPLIT_SEED_OFFSETS["train"] == 0  # preserves pinned train assignments
    assert SPLIT_SEED_OFFSETS["train"] != SPLIT_SEED_OFFSETS["test"]


# --------------------------------------------------------------------------
# D1/D2 — dataset-backed tests (gated: need the local MNIST cache)
# --------------------------------------------------------------------------

@requires_mnist
def test_spurious_assignment_is_access_order_independent():
    """The core D1 regression: shuffling access must not change any tint."""
    ds = ColoredMNIST(root=DATA_ROOT, split="test", p_corr=0.9,
                      seed=42, download=False)

    forward = [int(ds[i][2]) for i in range(50)]
    perm = np.random.RandomState(0).permutation(50)
    shuffled = [int(ds[int(i)][2]) for i in perm]
    # Same tints regardless of the order indices were touched.
    assert sorted(shuffled) == sorted(forward)
    assert all(shuffled[list(perm).index(i)] == forward[i] for i in range(50))

    # Repeated access to one index returns the identical image and tint.
    img_a, lab_a, spur_a = ds[7]
    img_b, lab_b, spur_b = ds[7]
    assert torch.equal(img_a, img_b)
    assert (lab_a, spur_a) == (lab_b, spur_b)


@requires_mnist
def test_same_seed_reproduces_assignment_across_instances():
    """Two fresh instances with the same seed agree per index (process-safe)."""
    ds1 = ColoredMNIST(root=DATA_ROOT, split="test", p_corr=0.9,
                       seed=7, download=False)
    ds2 = ColoredMNIST(root=DATA_ROOT, split="test", p_corr=0.9,
                       seed=7, download=False)
    assert np.array_equal(ds1.spurious_labels, ds2.spurious_labels)
    # ...and the tinted bytes for an arbitrary index match exactly.
    img1, _, _ = ds1[123]
    img2, _, _ = ds2[123]
    assert torch.equal(img1, img2)

    # A different seed yields a different assignment (seed is not inert).
    ds3 = ColoredMNIST(root=DATA_ROOT, split="test", p_corr=0.9,
                       seed=8, download=False)
    assert not np.array_equal(ds1.spurious_labels, ds3.spurious_labels)


@requires_mnist
def test_split_gives_distinct_effective_seed():
    """Same base seed for train and test still yields distinct assignment seeds."""
    train = ColoredMNIST(root=DATA_ROOT, split="train", p_corr=0.9,
                         seed=42, download=False)
    test = ColoredMNIST(root=DATA_ROOT, split="test", p_corr=0.9,
                        seed=42, download=False)
    assert train.effective_seed == 42 + SPLIT_SEED_OFFSETS["train"]
    assert test.effective_seed == 42 + SPLIT_SEED_OFFSETS["test"]
    assert train.effective_seed != test.effective_seed


@requires_mnist
def test_getitem_api_backwards_compatible():
    """__getitem__ still returns (img, label, spurious) with the documented types."""
    ds = ColoredMNIST(root=DATA_ROOT, split="test", p_corr=0.9,
                      seed=42, download=False)
    img, label, spurious = ds[0]
    assert isinstance(img, torch.Tensor)
    assert tuple(img.shape) == (3, 32, 32)
    assert img.dtype == torch.float32
    assert 0.0 <= float(img.min()) and float(img.max()) <= 1.0
    assert isinstance(label, int) and 0 <= label < 10
    assert isinstance(spurious, int) and 0 <= spurious < 10
    # The returned tint index matches the precomputed assignment.
    assert spurious == int(ds.spurious_labels[0])
