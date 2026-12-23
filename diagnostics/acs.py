"""Axis-wise causal sensitivity from standardized intervention responses."""
import copy

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


@torch.no_grad()
def average_causal_sensitivity(encoder, scm, n_samples=2048, delta=1.0,
                               batch_size=64, device=torch.device("cpu"),
                               representation="encoder", propagate=False,
                               standardize=True, seed=0, references=True,
                               target="causal"):
    """Match target rows of S to coordinates. ACS averages concentration times
    selectivity per causal latent. Selectivity includes all latent responses.
    Direct shifts leave descendants fixed unless propagate is enabled.
    """
    if representation not in ("encoder", "projection") or delta <= 0 or n_samples < 2:
        raise ValueError("Invalid representation, delta or sample count")
    was_training = encoder.training
    encoder.eval()
    encoder.to(device)
    gen = torch.Generator().manual_seed(seed)
    z, eps = scm.sample_prior_with_noise(n_samples, gen)
    if target not in ("causal", "nuisance"):
        raise ValueError("target must be causal or nuisance")
    causal = scm.get_causal_latent_indices()
    # ConfoundedSCM can deliberately hold a non-parent fixed across views.
    # Such coordinates are not augmentation-varied and cannot be nuisance targets.
    fixed = scm._fixed_dims() if hasattr(scm, "_fixed_dims") else set(causal)
    targets = causal if target == "causal" else [i for i in range(scm.latent_dim) if i not in fixed]
    if not targets:
        raise ValueError("target latent set is empty")

    def encode(model, latent):
        out = []
        # Use common observation noise for base and intervention so sensitivity
        # measures the intervention alone.
        noise_gen = torch.Generator().manual_seed(seed + 123)
        for chunk in latent.split(batch_size):
            x = scm.render(chunk.to(device), generator=noise_gen)
            h, p = model(x)
            out.append((h if representation == "encoder" else p).float().cpu())
        return torch.cat(out)

    def summarize(matrix, std):
        rows, cols = linear_sum_assignment(-matrix[targets])
        match = [(targets[int(i)], int(j)) for i, j in zip(rows, cols)]
        per = []
        for i, j in match:
            v = float(matrix[i, j])
            c = v / max(float(matrix[i].sum()), 1e-12)
            s = v / max(float(matrix[:, j].sum()), 1e-12)
            per.append(dict(latent=i, matched_coord=j, concentration=c,
                            selectivity=s, acs=c*s))
        if len(per) != len(targets):
            raise ValueError("Representation dimension must cover target latents")
        return dict(acs=float(np.mean([v["acs"] for v in per])),
                    concentration=float(np.mean([v["concentration"] for v in per])),
                    selectivity=float(np.mean([v["selectivity"] for v in per])),
                    sensitivity_matrix=matrix, matching=match, per_latent=per,
                    coordinate_std=std.numpy())

    def measure(model, rotate=False):
        base = encode(model, z)
        std = base.std(0, unbiased=False).clamp_min(1e-6) if standardize else torch.ones(base.shape[1])
        if rotate:
            g = torch.Generator().manual_seed(seed + 91)
            q, _ = torch.linalg.qr(torch.randn(base.shape[1], base.shape[1], generator=g))
            std = (base @ q).std(0, unbiased=False).clamp_min(1e-6) if standardize else std
        rows = []
        for i in range(scm.latent_dim):
            changed = scm.intervene(z, eps, i, delta=delta, propagate=propagate)
            diff = encode(model, changed) - base
            if rotate:
                diff = diff @ q
            rows.append((diff.abs() / std).mean(0).numpy())
        return summarize(np.asarray(rows), std)

    try:
        result = measure(encoder)
        result.update(representation=representation, target=target, propagate=propagate, delta=delta,
                      n_samples=n_samples, seed=seed)
        if references:
            with torch.random.fork_rng():
                torch.manual_seed(seed)
                random_encoder = copy.deepcopy(encoder)
                for module in random_encoder.modules():
                    if hasattr(module, "reset_parameters"):
                        module.reset_parameters()
                random_encoder.eval()
                result["references"] = {
                    "random_encoder": measure(random_encoder)["acs"],
                    "rotated": measure(encoder, rotate=True)["acs"],
                }
        return result
    finally:
        encoder.train(was_training)
