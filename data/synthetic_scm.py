"""Synthetic SCM benchmark suite for causal representation learning.

Three benchmarks:
  (A) IndependentSCM  — all latents mutually independent
  (B) CausalChainSCM  — causal chain: z1 -> z2 -> z3 -> ... -> zD
  (C) ConfoundedSCM   — confounder u influences two observed latents

Each generator:
  - samples from its prior p(z), optionally retaining the exogenous noise
    (``sample_prior_with_noise``)
  - renders a pixel observation via a decoder whose weights are a pure
    function of ``seed`` (built under ``torch.random.fork_rng`` so neither
    the global RNG state nor the process/seed changes the benchmark)
  - supports two-view sampling (``sample_pair``): the causal parents S are
    IDENTICAL in both views and everything else is resampled from its
    exogenous noise — this is the augmentation the CIR assumption requires
  - supports interventions with explicit shift (``delta``) vs. hard-set
    (``value``) semantics and optional propagation to descendants

Nuisance exogenous noise is drawn from ``nuisance_dist`` in
{"laplace", "uniform", "gaussian"}, each normalized to unit variance.
Non-Gaussian is the default because the conditional-independence theory
requires it; "gaussian" is the ablation.

Causal parents S and latent structure are configurable.
"""

import math
from typing import List, Optional, Tuple

import torch

NOISE_DISTS = ("laplace", "uniform", "gaussian")


def _noise(kind: str, shape, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Unit-variance exogenous noise from the requested family (CPU tensor)."""
    if kind == "gaussian":
        return torch.randn(shape, generator=generator)
    if kind == "laplace":
        # Inverse-CDF sample of Laplace(0, b) with b = 1/sqrt(2) (variance 2b^2 = 1).
        u = torch.rand(shape, generator=generator) - 0.5  # (-0.5, 0.5)
        b = 1.0 / math.sqrt(2.0)
        return -b * torch.sign(u) * torch.log1p(-2.0 * u.abs())
    if kind == "uniform":
        # U(-sqrt(3), sqrt(3)) has variance 1.
        return (torch.rand(shape, generator=generator) - 0.5) * (2.0 * math.sqrt(3.0))
    raise ValueError(f"Unknown noise kind '{kind}'. Options: {list(NOISE_DISTS)}")


class _BaseSCM:
    """Base class for synthetic SCM generators."""

    def __init__(
        self,
        causal_parents: List[int],
        img_size: int = 32,
        latent_dim: int = 8,
        seed: int = 42,
        nuisance_dist: str = "laplace",
        obs_noise_std: float = 0.0,
    ):
        if nuisance_dist not in NOISE_DISTS:
            raise ValueError(
                f"nuisance_dist must be one of {list(NOISE_DISTS)}, got '{nuisance_dist}'"
            )
        self.causal_parents = list(causal_parents)
        self.img_size = img_size
        self.latent_dim = latent_dim
        self.seed = int(seed)
        self.nuisance_dist = nuisance_dist
        self.obs_noise_std = float(obs_noise_std)
        self._decoder = None  # built lazily under fork_rng in _init_renderer

    # ------------------------------------------------------------------
    # Renderer: a pure function of self.seed
    # ------------------------------------------------------------------
    def _init_renderer(self):
        """Build the decoder under a forked RNG after seeding with self.seed.

        ``fork_rng`` saves and restores the global CPU/CUDA RNG states, so the
        decoder weights depend only on ``self.seed`` — never on the model seed
        or on which process builds it. The decoder is then frozen
        (``requires_grad_(False)``, ``eval()``) so it can never be updated or
        perturbed by train/eval mode.
        """
        with torch.random.fork_rng():
            torch.manual_seed(self.seed)
            decoder = torch.nn.Sequential(
                torch.nn.Linear(self.latent_dim, 64),
                torch.nn.ReLU(),
                torch.nn.Linear(64, 128),
                torch.nn.ReLU(),
                torch.nn.Linear(128, 3 * self.img_size * self.img_size),
                torch.nn.Sigmoid(),
            )
        for p in decoder.parameters():
            p.requires_grad_(False)
        decoder.eval()
        self._decoder = decoder

    @property
    def decoder(self) -> torch.nn.Module:
        if self._decoder is None:
            self._init_renderer()
        return self._decoder

    def render(
        self,
        z: torch.Tensor,
        generator: Optional[torch.Generator] = None,
        obs_noise_std: Optional[float] = None,
    ) -> torch.Tensor:
        """Render latents to pixel images, shape (B, 3, H, W) in [0, 1].

        ``obs_noise_std`` (default: the instance value, usually 0.0) adds
        i.i.d. Gaussian pixel noise per view, drawn from ``generator`` (a CPU
        generator) and clamped to [0, 1].
        """
        decoder = self.decoder
        if next(decoder.parameters()).device != z.device:
            decoder = decoder.to(z.device)
        with torch.no_grad():
            raw = decoder(z)
        x = raw.reshape(-1, 3, self.img_size, self.img_size)
        std = self.obs_noise_std if obs_noise_std is None else float(obs_noise_std)
        if std > 0.0:
            noise = torch.randn(tuple(x.shape), generator=generator).to(x.device)
            x = (x + std * noise).clamp(0.0, 1.0)
        return x

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------
    def sample_prior(self, n: int, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """Sample z ~ p(z). Returns shape (n, latent_dim)."""
        z, _ = self.sample_prior_with_noise(n, generator)
        return z

    def sample_prior_with_noise(
        self, n: int, generator: Optional[torch.Generator] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample (z, eps): latents and their exogenous noise.

        ``eps`` carries enough information to recompute descendants under
        ``intervene(..., propagate=True)`` (see each subclass).
        """
        raise NotImplementedError

    def sample_pair(
        self, n: int, generator: Optional[torch.Generator] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample a paired batch (z1, z2) for two-view contrastive training.

        The causal parents S are IDENTICAL in both views; every other node is
        resampled from its exogenous noise (the augmentation perturbs only
        non-causal content, which is Assumption 1 of the paper).
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Interventions
    # ------------------------------------------------------------------
    def intervene(
        self,
        z: torch.Tensor,
        eps: torch.Tensor,
        idx: int,
        delta: Optional[float] = None,
        value: Optional[float] = None,
        propagate: bool = False,
    ) -> torch.Tensor:
        """Intervene on latent ``idx``.

        Exactly one of:
          - ``delta``: a SHIFT — z_i becomes z_i + delta (additive).
          - ``value``: a hard set — z_i becomes value (do(z_i = value)).

        ``propagate=True`` recomputes the descendants of ``idx`` from the
        stored exogenous noise ``eps``. This only matters for the chain SCM.
        For the independent SCM there are no edges between observed latents;
        for the confounded SCM the two coupled latents are related through the
        *unobserved* confounder u (neither is an ancestor of the other), so a
        hard intervention on an observed latent has no observed descendants to
        propagate to. In both cases propagation is a documented no-op.
        """
        if (delta is None) == (value is None):
            raise ValueError("Exactly one of delta (shift) or value (set) is required.")
        z_interv = z.clone()
        if delta is not None:
            z_interv[:, idx] = z_interv[:, idx] + float(delta)
        else:
            z_interv[:, idx] = float(value)
        if propagate:
            z_interv = self._propagate(z_interv, eps, idx)
        return z_interv

    def _propagate(
        self, z: torch.Tensor, eps: torch.Tensor, idx: int
    ) -> torch.Tensor:
        """Recompute descendants of ``idx`` from stored noise. No-op by default."""
        return z

    def get_causal_latent_indices(self) -> List[int]:
        return list(self.causal_parents)

    def get_nuisance_latent_indices(self) -> List[int]:
        all_idxs = list(range(self.latent_dim))
        return [i for i in all_idxs if i not in self.causal_parents]


class IndependentSCM(_BaseSCM):
    """(A) z_i = eps_i for all i; no causal structure among the latents.

    Structural noise for the causal parents is standard normal; nuisance dims
    draw from ``nuisance_dist`` (unit variance).
    """

    def sample_prior_with_noise(self, n, generator=None):
        eps = torch.empty(n, self.latent_dim)
        causal = self.get_causal_latent_indices()
        nuisance = self.get_nuisance_latent_indices()
        if causal:
            eps[:, causal] = _noise("gaussian", (n, len(causal)), generator)
        if nuisance:
            eps[:, nuisance] = _noise(self.nuisance_dist, (n, len(nuisance)), generator)
        z = eps.clone()  # structural equations: z_i = eps_i
        return z, eps

    def sample_pair(self, n, generator=None):
        z1, _ = self.sample_prior_with_noise(n, generator)
        z2 = z1.clone()
        nuisance = self.get_nuisance_latent_indices()
        if nuisance:
            z2[:, nuisance] = _noise(self.nuisance_dist, (n, len(nuisance)), generator)
        return z1, z2


class CausalChainSCM(_BaseSCM):
    """(B) Linear causal chain: z_1 ~ noise, z_i = 0.8*z_{i-1} + 0.6*eps_i.

    Causal parents S are the first len(causal_parents) latents in the chain.
    Node noise is standard normal for causal nodes and ``nuisance_dist`` for
    nuisance nodes.
    """

    def __init__(self, causal_parents: List[int], **kwargs):
        super().__init__(causal_parents, **kwargs)
        self._chain_coeffs = 0.8
        self._chain_noise_std = 0.6

    def _node_noise(self, n, generator=None) -> torch.Tensor:
        causal = set(self.causal_parents)
        eps = torch.empty(n, self.latent_dim)
        for i in range(self.latent_dim):
            kind = "gaussian" if i in causal else self.nuisance_dist
            eps[:, i] = _noise(kind, (n,), generator)
        return eps

    def sample_prior_with_noise(self, n, generator=None):
        eps = self._node_noise(n, generator)
        z = torch.zeros(n, self.latent_dim)
        z[:, 0] = eps[:, 0]
        for i in range(1, self.latent_dim):
            z[:, i] = self._chain_coeffs * z[:, i - 1] + self._chain_noise_std * eps[:, i]
        return z, eps

    def sample_pair(self, n, generator=None):
        z1, _ = self.sample_prior_with_noise(n, generator)
        z2 = z1.clone()
        causal = set(self.causal_parents)
        new_eps = self._node_noise(n, generator)
        if 0 not in causal:
            z2[:, 0] = new_eps[:, 0]
        for i in range(1, self.latent_dim):
            if i in causal:
                continue  # parents' values stay identical across views
            # Recompute this node through the chain from fresh noise.
            z2[:, i] = self._chain_coeffs * z2[:, i - 1] + self._chain_noise_std * new_eps[:, i]
        return z1, z2

    def _propagate(self, z, eps, idx):
        # Descendants of node idx are the chain nodes after it; recompute them
        # from their stored exogenous noise.
        for i in range(idx + 1, self.latent_dim):
            z[:, i] = self._chain_coeffs * z[:, i - 1] + self._chain_noise_std * eps[:, i]
        return z


class ConfoundedSCM(_BaseSCM):
    """(C) A confounder u influences two observed latents (z_j, z_k).

    z_j = u + scale * eps_j
    z_k = u + scale * eps_k
    All other latents are independent.
    """

    def __init__(
        self,
        causal_parents: List[int],
        confounded_pair: Tuple[int, int] = (0, 1),
        confounder_noise_scale: float = 0.3,
        **kwargs,
    ):
        super().__init__(causal_parents, **kwargs)
        self._confounded_pair = tuple(confounded_pair)
        self._confounder_noise_scale = confounder_noise_scale

    def _fixed_dims(self) -> set:
        # The pair coincides with the causal parents by default; keep both
        # fixed so two-view invariance always holds for S.
        return set(self.causal_parents) | set(self._confounded_pair)

    def sample_prior_with_noise(self, n, generator=None):
        pair = set(self._confounded_pair)
        others = [i for i in range(self.latent_dim) if i not in pair]
        causal = set(self.causal_parents)
        eps = torch.empty(n, self.latent_dim)
        z = torch.empty(n, self.latent_dim)
        for i in others:
            kind = "gaussian" if i in causal else self.nuisance_dist
            eps[:, i] = _noise(kind, (n,), generator)
            z[:, i] = eps[:, i]
        j, k = self._confounded_pair
        eps[:, j] = _noise("gaussian", (n,), generator)
        eps[:, k] = _noise("gaussian", (n,), generator)
        u = _noise("gaussian", (n,), generator)
        scale = self._confounder_noise_scale
        z[:, j] = u + scale * eps[:, j]
        z[:, k] = u + scale * eps[:, k]
        # Stored per-node noise: the realized values. The shared confounder u
        # is unobserved and not part of the per-node noise; propagation is a
        # no-op for this SCM (see _propagate).
        return z, z.clone()

    def sample_pair(self, n, generator=None):
        z1, _ = self.sample_prior_with_noise(n, generator)
        z2 = z1.clone()
        fixed = self._fixed_dims()  # causal parents S and the confounded pair
        causal = set(self.causal_parents)
        resample = [i for i in range(self.latent_dim) if i not in fixed]
        for i in resample:
            kind = "gaussian" if i in causal else self.nuisance_dist
            z2[:, i] = _noise(kind, (n,), generator)
        return z1, z2

    def _propagate(self, z, eps, idx):
        # The confounded pair is coupled through the *unobserved* confounder u,
        # not through a directed edge, and every other node is independent:
        # a hard intervention on an observed latent has no observed
        # descendants. Propagation is intentionally a no-op.
        return z


def get_scm(name: str, **kwargs) -> _BaseSCM:
    mapping = {
        "independent": IndependentSCM,
        "causal_chain": CausalChainSCM,
        "confounded": ConfoundedSCM,
    }
    if name not in mapping:
        raise ValueError(f"Unknown SCM '{name}'. Options: {list(mapping.keys())}")
    if name != "confounded":
        kwargs.pop("confounded_pair", None)
        kwargs.pop("confounder_noise_scale", None)
    return mapping[name](**kwargs)
