"""Run and summarize the Table 1 matrix."""
import argparse
import csv
import hashlib
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.configs import get_config
from experiments.train import main as train_main, find_latest_ckpt

METHODS = ["simclr", "simclr_marginal", "resid_cov", "barlow_twins", "vicreg", "cir"]
SEEDS = [0, 1, 2]
_COEFFICIENT_FIELDS = {"cir": "hsic_lambda", "simclr_marginal": "hsic_lambda",
                       "resid_cov": "hsic_lambda", "barlow_twins": "bt_lambd",
                       "vicreg": "vicreg_cov_coeff"}
_DATASET_CONFIGS = {
    "scm_independent": "config_cir_scm_a", "scm_causal_chain": "config_cir_scm_b",
    "scm_confounded": "config_cir_scm_c", "colored_mnist": "config_cir_cmnist",
    "waterbirds": "config_cir_waterbirds",
}
ALL_METRICS = ["acs", "acs_causal", "acs_nuisance", "resid_rms_final", "itg_drop", "acc_corr", "acc_interv", "acc_anti",
               "acc_avg", "acc_worst_group", "train_loss", "eval_loss"]


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _config_hash(data, method, dataset, seed, run_name):
    """Hash the resolved scientific configuration, excluding cell identity."""
    config = data.get("meta", {}).get("config")
    if not isinstance(config, dict):
        raise ValueError(f"Missing resolved configuration in {run_name}")
    expected = get_config(_DATASET_CONFIGS[dataset])
    if (config.get("method") != method or config.get("dataset") != expected.dataset
            or config.get("scm_name") != expected.scm_name
            or config.get("seed") != seed or config.get("run_name") != run_name):
        raise ValueError(f"Run identity disagrees with configuration: {run_name}")
    comparable = {key: value for key, value in config.items()
                  if key not in ("seed", "run_name", "resume")}
    serialized = json.dumps(comparable, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def aggregate(output_dir, methods=None, datasets=None, seeds=None, allow_partial=False):
    root = Path(output_dir)
    rows, summaries, missing = [], [], []
    for method in methods or METHODS:
        for dataset in datasets or _DATASET_CONFIGS:
            group = []
            for seed in seeds or SEEDS:
                path = root / f"{method}_{dataset}_seed={seed}" / "metrics.json"
                if not path.exists():
                    missing.append(str(path))
                    continue
                data = json.loads(path.read_text())
                if not data.get("completed"):
                    missing.append(str(path))
                    continue
                final = data.get("final", {})
                digest = _config_hash(data, method, dataset, seed, path.parent.name)
                row = dict(method=method, dataset=dataset, seed=seed, config_hash=digest)
                row.update({k: data[k][-1] for k in ("train_loss", "eval_loss") if data.get(k)})
                if "acs" in final:
                    row["acs"] = final["acs"]["acs"]
                for key in ("acs_causal", "acs_nuisance"):
                    if key in final:
                        row[key] = final[key]
                stats = data.get("history", {}).get("cir_stats", data.get("cir_stats", []))
                if stats:
                    row["resid_rms_final"] = stats[-1]["resid_rms"]
                row.update({k: v for k, v in final.get("itg", {}).items() if k in ALL_METRICS})
                group.append(row)
            rows.extend(group)
            if group:
                hashes = {r["config_hash"] for r in group}
                if len(hashes) != 1:
                    raise ValueError(f"Run configuration mismatch across seeds: {method}/{dataset}")
                summary = dict(method=method, dataset=dataset, n_seeds=len(group), config_hash=hashes.pop())
                for key in ALL_METRICS:
                    vals = [r[key] for r in group if key in r]
                    summary[key + "_mean"] = float(np.mean(vals)) if vals else None
                    summary[key + "_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan") if vals else None
                summaries.append(summary)
    write_csv(root / "results_by_dataset.csv", rows, ["method", "dataset", "seed", "config_hash"] + ALL_METRICS)
    fields = ["method", "dataset", "n_seeds", "config_hash"] + [k + "_" + s for k in ALL_METRICS for s in ("mean", "std")]
    write_csv(root / "results_by_dataset_summary.csv", summaries, fields)
    if missing and not allow_partial:
        raise RuntimeError(f"{len(missing)} requested runs are missing or incomplete")
    return rows, summaries


def run_table1(datasets=None, methods=None, seeds=None, output_dir="outputs/paper",
               ckpt_root=None, budget="full", dry_run=False, allow_partial=False,
               selected_hparams=None):
    methods, datasets, seeds = methods or METHODS, datasets or list(_DATASET_CONFIGS), seeds or SEEDS
    cells = [(m, d, s) for m in methods for d in datasets for s in seeds]
    print("Run matrix", *cells, sep="\n")
    root = Path(output_dir)
    if dry_run:
        return
    if budget == "full":
        for method, dataset, _ in cells:
            if method not in _COEFFICIENT_FIELDS:
                continue
            try:
                selected = float(selected_hparams[dataset][method])
            except (TypeError, KeyError, ValueError):
                raise ValueError(f"Missing selected validation weight for {dataset}/{method}") from None
            if not math.isfinite(selected) or selected <= 0:
                raise ValueError(f"Invalid selected validation weight for {dataset}/{method}")
    failures = []
    for method, dataset, seed in cells:
        name = f"{method}_{dataset}_seed={seed}"
        path = root / name
        try:
            cfg = get_config(_DATASET_CONFIGS[dataset])
            cfg.method, cfg.seed, cfg.num_seeds = method, seed, 1
            cfg.run_name, cfg.output_dir = name, str(root)
            if ckpt_root is not None:
                cfg.ckpt_root = ckpt_root
            if budget == "full" and method in _COEFFICIENT_FIELDS:
                setattr(cfg, _COEFFICIENT_FIELDS[method], float(selected_hparams[dataset][method]))
            if budget != "full":
                cfg.epochs = 1 if budget == "smoke" else 10
                cfg.train_subset = cfg.batch_size * (2 if budget == "smoke" else 20)
                cfg.scm_train_size = cfg.train_subset
                cfg.scm_val_size = cfg.batch_size
                cfg.cmnist_val_size = 128
                cfg.backbone = "small_cnn"
                cfg.proj_hidden_dim = 64
                cfg.proj_out_dim = 8
                cfg.rff_dim = 16
                cfg.acs_n_samples = 16 if budget == "smoke" else 128
                cfg.eval_every = cfg.epochs
                cfg.device = "cpu" if budget == "smoke" else cfg.device
                cfg.num_workers = 0
                cfg.pretrained = False if budget == "smoke" else cfg.pretrained
            metrics = path / "metrics.json"
            if metrics.exists():
                existing = json.loads(metrics.read_text())
                if existing.get("completed"):
                    previous = dict(existing.get("meta", {}).get("config", {}))
                    expected = asdict(cfg)
                    previous.pop("resume", None)
                    expected.pop("resume", None)
                    if previous != expected:
                        raise ValueError(f"Completed run configuration mismatch: {name}")
                    print("Skipping", name)
                    continue
            cfg.resume = bool(find_latest_ckpt(cfg, path))
            train_main(cfg)
        except Exception as exc:
            failures.append(dict(method=method, dataset=dataset, seed=seed, error=str(exc)))
            print("Failed", name, exc)
            break
    if failures:
        failure_path = root / "failed_runs.csv"
        failure_path.parent.mkdir(parents=True, exist_ok=True)
        with failure_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["method", "dataset", "seed", "error"])
            if f.tell() == 0:
                writer.writeheader()
            writer.writerows(failures)
        # Never aggregate potentially incompatible completed cells as successes.
        raise RuntimeError(f"{len(failures)} run(s) failed; see {failure_path}")
    return aggregate(root, methods, datasets, seeds, allow_partial)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", choices=METHODS)
    p.add_argument("--datasets", nargs="+", choices=list(_DATASET_CONFIGS))
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--budget", choices=["smoke", "small", "full"], default="full")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--aggregate-only", action="store_true")
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--output-dir")
    p.add_argument("--ckpt-root")
    p.add_argument("--selected-hparams", help="Validation-selected coefficient JSON")
    a = p.parse_args()
    a.output_dir = a.output_dir or ("outputs/paper" if a.budget == "full" else f"outputs/{a.budget}")
    if a.aggregate_only:
        aggregate(a.output_dir, a.methods, a.datasets, a.seeds, a.allow_partial)
    else:
        selected = json.loads(Path(a.selected_hparams).read_text()) if a.selected_hparams else None
        run_table1(a.datasets, a.methods, a.seeds, a.output_dir, a.ckpt_root,
                   a.budget, a.dry_run, a.allow_partial, selected)
