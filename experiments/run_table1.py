"""Run and summarize the Table 1 matrix."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.configs import get_config
from experiments.train import main as train_main, find_latest_ckpt

METHODS = ["simclr", "simclr_marginal", "resid_cov", "barlow_twins", "vicreg", "cir"]
SEEDS = [0, 1, 2]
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
                row = dict(method=method, dataset=dataset, seed=seed)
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
                summary = dict(method=method, dataset=dataset, n_seeds=len(group))
                for key in ALL_METRICS:
                    vals = [r[key] for r in group if key in r]
                    summary[key + "_mean"] = float(np.mean(vals)) if vals else None
                    summary[key + "_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan") if vals else None
                summaries.append(summary)
    write_csv(root / "results_by_dataset.csv", rows, ["method", "dataset", "seed"] + ALL_METRICS)
    fields = ["method", "dataset", "n_seeds"] + [k + "_" + s for k in ALL_METRICS for s in ("mean", "std")]
    write_csv(root / "results_by_dataset_summary.csv", summaries, fields)
    if missing and not allow_partial:
        raise RuntimeError(f"{len(missing)} requested runs are missing or incomplete")
    return rows, summaries


def run_table1(datasets=None, methods=None, seeds=None, output_dir="outputs/paper",
               ckpt_root=None, budget="full", dry_run=False, allow_partial=False):
    methods, datasets, seeds = methods or METHODS, datasets or list(_DATASET_CONFIGS), seeds or SEEDS
    cells = [(m, d, s) for m in methods for d in datasets for s in seeds]
    print("Run matrix", *cells, sep="\n")
    root = Path(output_dir)
    seconds = []
    for path in root.glob("*/timing.csv"):
        try:
            with path.open() as f:
                seconds.extend(float(r["wall_seconds"]) for r in csv.DictReader(f))
        except (ValueError, KeyError):
            continue
    epoch_total = sum((1 if budget == "smoke" else 10 if budget == "small"
                       else get_config(_DATASET_CONFIGS[d]).epochs) for _, d, _ in cells)
    print("Estimated GPU hours (historical epoch-time proxy)",
          float(np.mean(seconds) * epoch_total / 3600) if seconds else "unknown")
    if dry_run:
        return
    failures = []
    for method, dataset, seed in cells:
        name = f"{method}_{dataset}_seed={seed}"
        path = root / name
        try:
            metrics = path / "metrics.json"
            if metrics.exists() and json.loads(metrics.read_text()).get("completed"):
                print("Skipping", name)
                continue
            cfg = get_config(_DATASET_CONFIGS[dataset])
            cfg.method, cfg.seed, cfg.num_seeds = method, seed, 1
            cfg.run_name, cfg.output_dir = name, str(root)
            if ckpt_root is not None:
                cfg.ckpt_root = ckpt_root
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
            cfg.resume = bool(find_latest_ckpt(cfg, path))
            train_main(cfg)
        except Exception as exc:
            failures.append(dict(method=method, dataset=dataset, seed=seed, error=str(exc)))
            print("Failed", name, exc)
    write_csv(root / "failed_runs.csv", failures, ["method", "dataset", "seed", "error"])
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
    a = p.parse_args()
    a.output_dir = a.output_dir or ("outputs/paper" if a.budget == "full" else f"outputs/{a.budget}")
    if a.aggregate_only:
        aggregate(a.output_dir, a.methods, a.datasets, a.seeds, a.allow_partial)
    else:
        run_table1(a.datasets, a.methods, a.seeds, a.output_dir, a.ckpt_root,
                   a.budget, a.dry_run, a.allow_partial)
