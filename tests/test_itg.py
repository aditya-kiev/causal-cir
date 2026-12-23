"""Unit tests for the ITG diagnostic (diagnostics/itg.py).

Fast and fully synthetic: no dataset download, no pretrained weights, no
network access. The synthetic features are linearly separable by label so
a linear probe on top of a randomly initialised encoder must achieve high
accuracy — if the probe/evaluation pipeline were mis-wired (labels
swapped, train/eval overlap, partial-loader scoring), these tests fail.

Covered:
  1. Required return keys, value ranges, and the documented accuracy_drop
     relation (relative percent: (acc_corr - acc_interv) / acc_corr * 100).
  2. Determinism: same seed -> identical numbers.
  3. Encoder frozen: parameters and BatchNorm running stats unchanged,
     no gradients, and the pre-call train/eval mode restored.
  4. Probe-train loader with a final partial batch of 1 sample.
  5. Both supported batch shapes: (x, y, spurious) and (x1, x2, y, spurious).
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from diagnostics.itg import invariance_to_spurious_correlation


class _SyntheticSpuriousDataset(Dataset):
    """Tiny (x, y, spurious) dataset, linearly separable by label.

    Feature 0 carries a strong label signal (|signal| = label_signal, sign
    +1 for y=1, -1 for y=0); all other dims are small noise. The spurious
    attribute equals the label when ``correlated=True`` and is flipped
    when ``correlated=False``.
    """

    def __init__(
        self,
        n: int,
        correlated: bool,
        seed: int,
        in_dim: int = 8,
        label_signal: float = 4.0,
        noise: float = 0.1,
    ):
        gen = torch.Generator().manual_seed(seed)
        y = torch.randint(0, 2, (n,), generator=gen)
        x = noise * torch.randn(n, in_dim, generator=gen)
        x[:, 0] += (2.0 * y.float() - 1.0) * label_signal
        s = y.clone() if correlated else 1 - y

        self.x, self.y, self.s = x, y, s

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.x[idx], int(self.y[idx]), int(self.s[idx])


class _TinyEncoder(nn.Module):
    """Randomly initialised small encoder returning (h, z).

    Mirrors models.encoder.Encoder's (h, z) contract. Includes
    BatchNorm1d and Dropout so the tests can detect train/eval mishandling:
    in train mode Dropout would make repeated runs differ, and BatchNorm
    would fail outright on a batch of 1 (and would update its running
    statistics).
    """

    def __init__(self, in_dim: int = 8, rep_dim: int = 4):
        super().__init__()
        self.fc = nn.Linear(in_dim, rep_dim)
        self.bn = nn.BatchNorm1d(rep_dim)
        self.dropout = nn.Dropout(0.5)
        self.proj = nn.Linear(rep_dim, 2)

    def forward(self, x: torch.Tensor):
        h = self.dropout(self.bn(self.fc(x.flatten(1))))
        z = self.proj(h)
        return h, z


def _make_encoder(seed: int = 0) -> _TinyEncoder:
    torch.manual_seed(seed)  # deterministic random init
    return _TinyEncoder()


def _make_loaders(
    n_train: int = 64,
    n_eval: int = 40,
    batch_size: int = 16,
    seed: int = 0,
):
    """Build (probe_train, corr, uncorr) loaders of (x, y, spurious).

    Same layout as experiments/train.py's eval loaders: shuffle=False,
    drop_last=False (final partial batch kept).
    """
    probe_train = _SyntheticSpuriousDataset(n_train, correlated=True, seed=seed)
    corr = _SyntheticSpuriousDataset(n_eval, correlated=True, seed=seed + 1)
    uncorr = _SyntheticSpuriousDataset(n_eval, correlated=False, seed=seed + 2)
    kw = dict(batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0)
    return (
        DataLoader(probe_train, **kw),
        DataLoader(corr, **kw),
        DataLoader(uncorr, **kw),
    )


def _run(encoder, loaders, **kwargs):
    """Call ITG with train.py's positional signature (+ kwargs)."""
    return invariance_to_spurious_correlation(
        encoder, loaders[0], loaders[1], loaders[2],
        torch.device("cpu"), **kwargs,
    )


def test_required_keys_ranges_and_drop_relation():
    """Required keys, valid ranges, full-loader counts, documented drop."""
    torch.manual_seed(0)
    encoder = _make_encoder()
    loaders = _make_loaders()
    res = _run(encoder, loaders, C=1.0)

    # Keys train.py reads, plus the audit trail.
    for key in ("accuracy_drop", "acc_corr", "acc_interv",
                "n_probe_train", "n_corr", "n_interv", "rep_dim",
                "itg_drop"):
        assert key in res, f"missing key {key!r}"

    acc_c, acc_u, drop = res["acc_corr"], res["acc_interv"], res["accuracy_drop"]
    assert 0.0 <= acc_c <= 1.0, f"acc_corr={acc_c} out of [0,1]"
    assert 0.0 <= acc_u <= 1.0, f"acc_interv={acc_u} out of [0,1]"
    assert np.isfinite(acc_c) and np.isfinite(acc_u) and np.isfinite(drop)

    # Documented relation: relative drop in percent.
    expected = (acc_c - acc_u) / max(acc_c, 1e-8) * 100.0
    assert abs(drop - expected) < 1e-9, (
        f"accuracy_drop={drop} != documented (corr-uncorr)/corr*100={expected}"
    )

    # Every sample of every loader was scored (full-loader coverage).
    assert res["n_probe_train"] == len(loaders[0].dataset)
    assert res["n_corr"] == len(loaders[1].dataset)
    assert res["n_interv"] == len(loaders[2].dataset)
    assert res["C"] == 1.0 and res["seed"] == 0
    assert res["probe_iters"] >= 1

    # Sanity: the synthetic label signal must survive a random encoder, so
    # the probe is actually measuring something (not degenerate at 0.5).
    assert acc_c > 0.8, f"acc_corr={acc_c} too low — label signal lost?"


def test_deterministic_same_seed():
    """Same seed -> bit-identical numbers; different seed stays valid."""
    torch.manual_seed(0)
    encoder = _make_encoder()
    loaders = _make_loaders()

    r1 = _run(encoder, loaders, seed=0)
    r2 = _run(encoder, loaders, seed=0)
    assert r1["acc_corr"] == r2["acc_corr"]
    assert r1["acc_interv"] == r2["acc_interv"]
    assert r1["accuracy_drop"] == r2["accuracy_drop"]
    assert r1["probe_iters"] == r2["probe_iters"]

    # A different seed must still yield a valid result. With the default
    # lbfgs solver the fit is deterministic, so equality here is allowed —
    # the contract is only that the SAME seed reproduces exactly.
    r3 = _run(encoder, loaders, seed=123)
    assert 0.0 <= r3["acc_corr"] <= 1.0
    assert 0.0 <= r3["acc_interv"] <= 1.0
    assert np.isfinite(r3["accuracy_drop"])


def test_encoder_frozen_and_mode_restored():
    """No parameter/BN-stat changes, no grads, train mode restored."""
    torch.manual_seed(0)
    encoder = _make_encoder()
    encoder.train()  # train.py calls ITG mid-training with the encoder in train mode
    for p in encoder.parameters():
        p.grad = None

    before = {k: v.clone() for k, v in encoder.state_dict().items()}
    requires_before = {n: p.requires_grad for n, p in encoder.named_parameters()}

    _run(encoder, _make_loaders(), seed=0)

    # Weights and BatchNorm running statistics untouched: extraction ran
    # in eval mode under no_grad, with no optimizer step anywhere.
    after = encoder.state_dict()
    assert before.keys() == after.keys()
    for k in before:
        assert torch.equal(before[k], after[k]), f"encoder state {k!r} changed"
    assert all(p.grad is None for p in encoder.parameters()), (
        "ITG leaked gradients into the encoder"
    )
    assert {n: p.requires_grad for n, p in encoder.named_parameters()} == requires_before

    # Pre-call mode restored (ITG must not silently leave the module in
    # eval mode for the caller's subsequent training).
    assert encoder.training is True


def test_single_sample_final_batch():
    """Probe-train loader whose last batch has exactly 1 sample works."""
    torch.manual_seed(0)
    encoder = _make_encoder()
    # 17 samples, batch_size 8 -> batches of 8, 8, 1 (final partial batch).
    loaders = _make_loaders(n_train=17, n_eval=5, batch_size=8)
    res = _run(encoder, loaders, seed=0)

    assert res["n_probe_train"] == 17
    assert res["n_corr"] == 5 and res["n_interv"] == 5
    assert 0.0 <= res["acc_corr"] <= 1.0
    assert 0.0 <= res["acc_interv"] <= 1.0
    assert np.isfinite(res["accuracy_drop"])


def test_paired_view_batches_supported():
    """(x1, x2, y, spurious) batches must not mis-read x2 as the label."""
    torch.manual_seed(0)
    encoder = _make_encoder()

    base = _SyntheticSpuriousDataset(40, correlated=True, seed=0)

    class _Paired(Dataset):
        """Same data as ``base`` but yielded as (x1, x2, y, spurious)."""

        def __len__(self):
            return len(base)

        def __getitem__(self, idx):
            x, y, s = base[idx]
            return x, x.clone(), y, s

    kw = dict(batch_size=8, shuffle=False, drop_last=False, num_workers=0)
    paired_loaders = (
        DataLoader(_Paired(), **kw),
        DataLoader(_Paired(), **kw),
        DataLoader(_Paired(), **kw),
    )
    plain_loaders = (
        DataLoader(base, **kw),
        DataLoader(base, **kw),
        DataLoader(base, **kw),
    )

    r_paired = _run(encoder, paired_loaders, seed=0)
    r_plain = _run(encoder, plain_loaders, seed=0)

    # Same underlying (x, y) data -> identical features -> identical scores.
    assert r_paired["acc_corr"] == r_plain["acc_corr"]
    assert r_paired["acc_interv"] == r_plain["acc_interv"]
    assert r_paired["n_probe_train"] == len(base)


if __name__ == "__main__":
    test_required_keys_ranges_and_drop_relation()
    test_deterministic_same_seed()
    test_encoder_frozen_and_mode_restored()
    test_single_sample_final_batch()
    test_paired_view_batches_supported()
    print("All ITG tests passed!")
