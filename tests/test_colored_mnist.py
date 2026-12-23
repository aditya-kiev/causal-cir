"""Optional tests using locally installed MNIST."""
import os
from pathlib import Path
import torch
import pytest
from data.colored_mnist import ColoredMNIST, TINT_COLORS

pytestmark = pytest.mark.skipif(os.environ.get("RUN_DATA_TESTS") != "1",
                               reason="requires local MNIST")


def test_fixed_tints_across_workers():
    ds = ColoredMNIST(root=str(Path(__file__).resolve().parents[1] / "data"),
                      split="test", seed=42, download=False)
    subset = torch.utils.data.Subset(ds, range(20))
    direct = next(iter(torch.utils.data.DataLoader(subset, batch_size=20)))
    worker = next(iter(torch.utils.data.DataLoader(subset, batch_size=20, num_workers=2)))
    for a, b in zip(direct, worker):
        assert torch.equal(a, b)
    image, _, tint = ds[0]
    assert image.shape == (3, 32, 32)
    assert torch.equal(TINT_COLORS[tint], TINT_COLORS[ds.spurious_labels[0]])
