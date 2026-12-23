import numpy as np
import torch
from torch import nn
from diagnostics.acs import average_causal_sensitivity
from experiments.train import build_eval_contrastive_loader
from losses.hsic import PairwiseHSICRFF, _coordinate_bandwidths
from tests.test_train import _TinyBase
from torchvision import transforms as T


class IdentityEncoder(nn.Module):
    def forward(self, x):
        h = x.flatten(1)
        return h, h


def test_fixed_validation_views_repeat():
    transform = T.Compose([T.RandomHorizontalFlip(p=0.5)])
    loader = build_eval_contrastive_loader(_TinyBase(), transform, 4, seed=7)
    a = next(iter(loader))
    b = next(iter(loader))
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_bandwidth_per_column_and_features_stable():
    g = torch.Generator().manual_seed(2)
    x = torch.randn(50, 3, generator=g)
    sigma, _ = _coordinate_bandwidths(x)
    scaled, _ = _coordinate_bandwidths(x * 7)
    assert torch.allclose(scaled, sigma * 7)
    module = PairwiseHSICRFF(n_features=32)
    module(x)
    w = module._W.clone()
    module(x * 2)
    assert torch.equal(w, module._W)
    assert not torch.equal(w[0], w[1])


def test_acs_uses_causal_matching_and_all_latents():
    from data.synthetic_scm import get_scm
    scm = get_scm("independent", causal_parents=[0, 1], img_size=4)
    result = average_causal_sensitivity(IdentityEncoder(), scm, n_samples=16)
    assert result["sensitivity_matrix"].shape == (8, 48)
    assert len(result["matching"]) == 2
    assert set(result["references"]) == {"random_encoder", "rotated"}
    assert np.isclose(result["acs"], np.mean([r["acs"] for r in result["per_latent"]]))


def test_nuisance_acs_excludes_fixed_confounded_nonparents():
    from data.synthetic_scm import get_scm
    scm = get_scm("confounded", causal_parents=[0, 1], confounded_pair=(0, 2), img_size=4)
    result = average_causal_sensitivity(IdentityEncoder(), scm, n_samples=16,
                                        target="nuisance", references=False)
    assert {i for i, _ in result["matching"]} == {3, 4, 5, 6, 7}
    assert result["sensitivity_matrix"].shape[0] == 8
