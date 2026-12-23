# State at start of TMLR work

- Starting branch: `fix/audit-2026-12`, commit `f1ec23f`. Default remote branch: `origin/main`.
- Audit groups A–I are present in the branch history. The working tree was clean.
- Baseline `.venv\Scripts\python.exe -m pytest -q -rs`: 65 passed, 5 skipped, 5 warnings. One skip requires local MNIST; four require the opt-in local MNIST cache (`RUN_DATA_TESTS=1`).
- Windows reports an NVIDIA RTX 3050 with 4 GiB VRAM and 16,831,893,504 bytes of system memory. The installed PyTorch is `2.13.0+cpu` and reports CUDA unavailable. **MODE=CPU_ONLY** in the current environment; hardware detection alone does not prove GPU training works.
- `origin` is configured over HTTPS. Package downloads work. Push access has not been verified.
- No LaTeX source project was found in the repository. The supplied 10-page PDF is an old draft reference, not evidence for its numerical claims.
- The audit branch has latent-space SCM views, per-column HSIC, validation and runner work. The new nuisance ACS, selection protocol, linear study, reporting pipeline, preregistration, manuscript package, and associated tests remain to be implemented and verified against the new brief.
- No non-smoke experiment was run during discovery. The preregistration does not yet exist.
