"""Evaluate a saved encoder using its recorded configuration."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from experiments.configs import TrainConfig
from experiments.train import build_dataloaders, build_model_and_loss, json_safe, resolve_ckpt_dir
from diagnostics.acs import average_causal_sensitivity
from diagnostics.itg import invariance_to_spurious_correlation


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--rep", choices=["encoder", "projection"], default="encoder")
    a = p.parse_args()
    root = Path(a.run_dir)
    cfg = TrainConfig(**json.loads((root / "config.json").read_text(encoding="utf-8-sig")))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = build_model_and_loss(cfg, device)
    path = root / "best.pt"
    if not path.exists():
        path = resolve_ckpt_dir(cfg, root) / "latest.pt"
    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state.get("encoder_state_dict", state))
    scm, _, probe, envs, _, _ = build_dataloaders(cfg)
    result = average_causal_sensitivity(model, scm, n_samples=cfg.acs_n_samples,
        delta=cfg.acs_delta, device=device, representation=a.rep, seed=cfg.seed) if scm else (
        invariance_to_spurious_correlation(model, probe, envs, device=device, C=cfg.itg_C,
            seed=cfg.seed, waterbirds=cfg.dataset == "waterbirds"))
    (root / "eval.json").write_text(json.dumps(json_safe(result), indent=2), encoding="utf8")


if __name__ == "__main__":
    main()

