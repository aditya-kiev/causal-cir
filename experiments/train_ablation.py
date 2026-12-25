"""Sweep configuration fields under a shared budget."""
import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.configs import get_config
from experiments.train import main as train_main, find_latest_ckpt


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
    csv_path = root / "ablation.csv"
    previous_rows = []
    if csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            required = {"dataset", "method", "parameter", "value", "seed", "val_metric", "run_name"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError("Existing ablation CSV lacks run provenance; use a new output directory")
            previous_rows = list(reader)
        for row in previous_rows:
            name = row["run_name"]
            if Path(name).name != name:
                raise ValueError("Invalid run name in existing ablation CSV")
            path = root / name / "metrics.json"
            if not path.exists():
                raise ValueError(f"Missing metrics for existing ablation row: {name}")
            recorded = json.loads(path.read_text())
            if not recorded.get("completed") or float(row["val_metric"]) != float(recorded["final"]["val_metric"]):
                raise ValueError(f"Existing ablation row disagrees with metrics: {name}")
    for value in values:
        for seed in seeds:
            import copy
            cfg = get_config(config) if isinstance(config, str) else copy.deepcopy(config)
            if param not in cfg.__dataclass_fields__:
                raise ValueError(f"Unknown config field {param}")
            setattr(cfg, param, value)
            cfg.seed, cfg.output_dir = seed, str(root)
            cfg.selection_only = True
            dataset = f"scm_{cfg.scm_name}" if cfg.dataset == "scm" else cfg.dataset
            cfg.run_name = f"{cfg.method}_{dataset}_{param}={value}_seed={seed}"
            run_dir = root / cfg.run_name
            config_path, metrics_path = run_dir / "config.json", run_dir / "metrics.json"
            if run_dir.exists():
                if not config_path.exists():
                    raise RuntimeError(f"Refusing to overwrite incomplete run without config: {run_dir}")
                previous = json.loads(config_path.read_text())
                expected = asdict(cfg)
                previous.pop("resume", None)
                expected.pop("resume", None)
                if previous != expected:
                    raise RuntimeError(f"Run configuration mismatch: {run_dir}")
            data = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
            if not data.get("completed"):
                cfg.resume = bool(find_latest_ckpt(cfg, run_dir))
                if run_dir.exists() and not cfg.resume:
                    raise RuntimeError(f"Incomplete run has no resumable checkpoint: {run_dir}")
                train_main(cfg)
                data = json.loads(metrics_path.read_text())
            final = data["final"]
            rows.append(dict(dataset=dataset,
                             method=cfg.method, parameter=param, value=value,
                             coefficient=value, seed=seed, val_metric=final["val_metric"],
                             run_name=cfg.run_name))
    # Rebuild from validated previous rows and this invocation, retaining
    # one row per cell even when a completed invocation is repeated.
    merged = {}
    for row in previous_rows + rows:
        key = tuple(str(row[k]) for k in ("dataset", "method", "parameter", "value", "seed"))
        merged[key] = row
    fields = ["dataset", "method", "parameter", "value", "coefficient", "seed", "val_metric", "run_name"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(merged.values())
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
