# CIR: residual independence in contrastive learning

CIR adds pairwise Gaussian-kernel HSIC on paired-view residual coordinates to NT-Xent. This repository is an experimental implementation and archival technical note, not evidence of causal identification or downstream improvements. The associated current research direction is theoretical; no valid full experimental results are reported.

## Setup

Use Python 3.10 or later and install the appropriate PyTorch and torchvision builds for your hardware.

```sh
pip install -e ".[dev]"
pytest -q tests/test_hsic.py
```

Waterbirds additionally requires `pip install -e ".[waterbirds]"` and the dataset. The training scripts are research prototypes; no full benchmark run is required to understand the theory.

## Objective and limitations

The default residual stack contains the half-difference of two views and its negative. It does not provide twice as many independent pairs. The loss sums HSIC over ordered unequal coordinates, with a median bandwidth per nonconstant coordinate (range fallback when the median is zero). A numerical bandwidth floor may break exact scale invariance. The penalty is unconditional independence of residual coordinates, not conditional independence of the original representation.

`baselines/circe.py` is a paired-view prediction baseline retained under its legacy API name. It is not an implementation of the published CIRCE method. No comparison to published CIRCE is claimed.

## Research status

Values from the earlier benchmark tables and invalid protocols must not be used. The model selection code selects by held-out unregularized NT-Xent. Synthetic, Colored MNIST and Waterbirds scripts are retained for future validation; neither performance nor causal recovery has been established. The default regularization coefficient is a configuration choice, not a validated sweep result.

See `paper/main.tex` for the objective and scope, and `HANDOFF.md` for outstanding validation. Historical smoke checks are pipeline checks only.
