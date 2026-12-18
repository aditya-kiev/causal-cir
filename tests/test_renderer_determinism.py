"""A2: the renderer must be a pure function of ``scm.seed``.

The audit's "unseeded renderer" P0: building the decoder from the *global*
RNG made every process (and every ``torch.manual_seed``) produce a different
benchmark — the same config silently trained on different images.

Two properties are checked, both in subprocesses so that no shared Python
state can mask a leak:

  1. Two independent interpreter processes that build the SAME SCM and
     render the SAME latents must produce byte-identical images, even when
     each process seeds the global RNG differently.
  2. Inside one process, changing the global seed between two renders must
     not change the pixels.

Run:  python -m pytest tests/test_renderer_determinism.py -q
"""

import hashlib
import subprocess
import sys
import textwrap
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.synthetic_scm import get_scm  # noqa: E402

_SNIPPET = textwrap.dedent(
    """
    import hashlib, sys, torch
    sys.path.insert(0, sys.argv[1])
    from data.synthetic_scm import get_scm
    torch.manual_seed(int(sys.argv[2]))   # global RNG must NOT matter
    scm = get_scm("confounded", causal_parents=[0, 1])
    z = torch.zeros(4, scm.latent_dim)
    z[:, 0] = 1.0
    z[:, 1] = -0.5
    z[:, 2] = 0.25
    x = scm.render(z).detach()
    sys.stdout.write(hashlib.sha256(x.numpy().tobytes()).hexdigest())
    """
)


def _render_hash_in_subprocess(global_seed: int) -> str:
    proc = subprocess.run(
        [sys.executable, "-c", _SNIPPET, str(ROOT), str(global_seed)],
        capture_output=True, text=True, cwd=str(ROOT), timeout=300,
    )
    assert proc.returncode == 0, f"subprocess failed:\n{proc.stderr}"
    return proc.stdout.strip()


def _fixed_latents(scm) -> torch.Tensor:
    z = torch.zeros(4, scm.latent_dim)
    z[:, 0] = 1.0
    z[:, 1] = -0.5
    z[:, 2] = 0.25
    return z


def test_renderer_identical_across_processes_and_global_seeds():
    """Same SCM + same latents => same pixels, in any process, any seed."""
    h1 = _render_hash_in_subprocess(0)
    h2 = _render_hash_in_subprocess(12345)
    assert h1 and len(h1) == 64, f"bad hash output: {h1!r}"
    assert h1 == h2, (
        "renderer is not a pure function of scm.seed: two processes with "
        f"different global seeds produced {h1[:16]}... vs {h2[:16]}..."
    )

    # In-process: the global seed must not perturb the decoder either.
    torch.manual_seed(0)
    scm_a = get_scm("confounded", causal_parents=[0, 1])
    x_a = scm_a.render(_fixed_latents(scm_a))
    torch.manual_seed(999)
    scm_b = get_scm("confounded", causal_parents=[0, 1])
    x_b = scm_b.render(_fixed_latents(scm_b))
    inproc = hashlib.sha256(x_b.numpy().tobytes()).hexdigest()
    assert inproc == h1, (
        "in-process render differs from the cross-process render: "
        f"{inproc[:16]}... vs {h1[:16]}..."
    )
    assert torch.equal(x_a, x_b), "global seed changed the rendered pixels"


def test_renderer_frozen_and_deterministic_in_train_and_eval_mode():
    """The decoder must not be updated by .train() or repeated calls."""
    torch.manual_seed(7)
    scm = get_scm("independent", causal_parents=[0, 1])
    z = _fixed_latents(scm)
    scm.decoder.train()
    x_train = scm.render(z)
    scm.decoder.eval()
    x_eval = scm.render(z)
    assert torch.equal(x_train, x_eval), "train/eval mode changed the pixels"
    assert not any(p.requires_grad for p in scm.decoder.parameters()), (
        "decoder parameters must be frozen"
    )
    with torch.enable_grad():
        out = scm.decoder(z)
    assert not out.requires_grad, "decoder output must not require grad"
