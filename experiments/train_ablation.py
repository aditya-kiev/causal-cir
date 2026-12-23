"""Sweep configuration fields under a shared budget."""
import argparse
import csv
import json
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.configs import get_config
from experiments.train import main as train_main


def ladder_configs(base):
    """Return comparable variants for the residual and marginal baselines."""
    variants = [("simclr", "simclr", "stacked_pm", "projection"),
                ("resid_cov", "resid_cov", "stacked_pm", "projection"),
                ("cir_stacked", "cir", "stacked_pm", "projection"),
                ("cir_single", "cir", "single", "projection"),
                ("simclr_marginal", "simclr_marginal", "stacked_pm", "projection"),
                ("cir_encoder", "cir", "stacked_pm", "encoder")]
    import copy
    for name, method, residual, source in variants:
        cfg = copy.deepcopy(base)
        cfg.method, cfg.cir_residual_mode, cfg.cir_on = method, residual, source
        yield name, cfg


def parse_value(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def run_sweep(config, param, values, output_dir, seeds):
    rows = []
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    for value in values:
        for seed in seeds:
            import copy
            cfg = get_config(config) if isinstance(config, str) else copy.deepcopy(config)
            if param not in cfg.__dataclass_fields__:
                raise ValueError(f"Unknown config field {param}")
            setattr(cfg, param, value)
            cfg.seed, cfg.output_dir = seed, str(root)
            cfg.run_name = f"{cfg.method}_{param}={value}_seed={seed}"
            train_main(cfg)
            data = json.loads((root / cfg.run_name / "metrics.json").read_text())
            final = data["final"]
            rows.append(dict(method=cfg.method, parameter=param, value=value, seed=seed,
                val_loss=final["eval_loss"], **{k: v for k, v in final.get("itg", {}).items()
                                               if k.startswith("acc_")}))
    fields = sorted({k for row in rows for k in row})
    with (root / "ablation.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    # Select each seed's setting using validation loss only.
    for seed in seeds:
        best = min((r for r in rows if r["seed"] == seed), key=lambda r: r["val_loss"])
        print("Validation selection", seed, best["value"])
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--sweep")
    p.add_argument("--ladder", action="store_true")
    p.add_argument("--values", default="0.05")
    p.add_argument("--output-dir", default="outputs/ablations")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = p.parse_args()
    values = [parse_value(v) for v in a.values.split(",")]
    if a.ladder:
        for name, cfg in ladder_configs(get_config(a.config)):
            run_sweep(cfg, "hsic_lambda", values if cfg.method != "simclr" else values[:1],
                      str(Path(a.output_dir) / name), a.seeds)
    elif a.sweep:
        run_sweep(a.config, a.sweep, values, a.output_dir, a.seeds)
    else:
        p.error("Supply --sweep or --ladder")
