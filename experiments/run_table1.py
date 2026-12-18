"""Reproducible Table 1 runner and disk-backed aggregator."""

import argparse
import csv
import json
import re
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.configs import TrainConfig, get_config
from experiments.train import main as train_main, find_latest_ckpt, _collect_repro_meta

METHODS = ["simclr", "simclr_marginal", "barlow_twins", "vicreg", "cir"]
SEEDS = [0, 1, 2]
QUICK_METHODS, QUICK_SEEDS = ["simclr", "simclr_marginal", "cir"], [0]
_DATASET_CONFIGS = {
    "scm_independent": "config_cir_scm_a", "scm_causal_chain": "config_cir_scm_b",
    "scm_confounded": "config_cir_scm_c", "colored_mnist": "config_cir_cmnist",
    "waterbirds": "config_cir_waterbirds",
}
ALL_METRICS = ["acs", "acs_enc", "acs_proj", "itg_drop", "acc_corr", "acc_uncorr",
               "resid_hsic_final", "train_loss", "eval_loss"]
_RUN_RE = re.compile(r"^(?P<method>.+)_(?P<dataset>scm_independent|scm_causal_chain|scm_confounded|colored_mnist|waterbirds)_seed=(?P<seed>\d+)$")


def _scalarize(payload):
    """Flatten final scalar values."""
    row = {}
    for key, value in payload.items():
        if key == "meta" or isinstance(value, dict):
            continue
        if isinstance(value, list):
            value = value[-1] if value else None
        if isinstance(value, (int, float)):
            value = float(value)
        row[key] = value
    return row


def _mean_std(rows, keys):
    result = {}
    for key in keys:
        values = [r[key] for r in rows if isinstance(r.get(key), (float, int))]
        result[key + "_mean"] = float(np.mean(values)) if values else None
        result[key + "_std"] = float(np.std(values)) if values else None
    return result


def _across_dataset(summaries, keys):
    result = {}
    for key in keys:
        means = [r[key + "_mean"] for r in summaries if r.get(key + "_mean") is not None]
        stds = [r[key + "_std"] for r in summaries if r.get(key + "_mean") is not None]
        result[key + "_mean"] = float(np.mean(means)) if means else None
        result[key + "_std_across_datasets"] = float(np.std(means)) if means else None
        result[key + "_std_within_datasets"] = float(np.mean(stds)) if stds else None
        result[key + "_n_datasets"] = len(means)
    return result


def _write(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _read_runs(output_dir):
    rows = []
    for metrics_path in sorted(Path(output_dir).glob("*/metrics.json")):
        match = _RUN_RE.match(metrics_path.parent.name)
        if not match:
            continue
        with metrics_path.open() as handle:
            metrics = _scalarize(json.load(handle))
        rows.append({"method": match["method"], "dataset": match["dataset"],
                     "seed": int(match["seed"]), **metrics})
    return rows


def aggregate(output_dir, methods=None, datasets=None, seeds=None, allow_partial=False):
    """Rebuild all CSVs from metrics files and verify requested cells."""
    output_dir = Path(output_dir)
    rows = _read_runs(output_dir)
    _write(output_dir / "results_by_dataset.csv", rows, ["method", "dataset", "seed"] + ALL_METRICS)
    groups = {}
    for row in rows:
        groups.setdefault((row["method"], row["dataset"]), []).append(row)
    summaries = []
    for (method, dataset), group in sorted(groups.items()):
        summary = {"method": method, "dataset": dataset, "config": _DATASET_CONFIGS[dataset],
                   "n_seeds": len(group)}
        summary.update(_mean_std(group, ALL_METRICS))
        summaries.append(summary)
    summary_fields = (["method", "dataset", "config", "n_seeds"] +
                      [m + "_" + stat for m in ALL_METRICS for stat in ("mean", "std")])
    _write(output_dir / "results_by_dataset_summary.csv", summaries, summary_fields)
    average_rows = []
    for method in sorted({r["method"] for r in rows} | set(methods or [])):
        selected = [r for r in summaries if r["method"] == method]
        summary = {"method": method, "n_seeds": min((r["n_seeds"] for r in selected), default=0)}
        summary.update(_across_dataset(selected, ALL_METRICS))
        average_rows.append(summary)
    average_fields = (["method", "n_seeds"] +
                      [m + "_" + stat for m in ALL_METRICS for stat in
                       ("mean", "std_across_datasets", "std_within_datasets", "n_datasets")])
    _write(output_dir / "results_table1_avg.csv", average_rows, average_fields)
    expected = {(m, d, int(s)) for m in (methods or METHODS)
                for d in (datasets or list(_DATASET_CONFIGS)) for s in (seeds or SEEDS)}
    present = {(r["method"], r["dataset"], r["seed"]) for r in rows}
    missing = sorted(expected - present)
    if missing:
        print("Missing Table 1 cells:")
        for cell in missing:
            print("  " + "/".join(map(str, cell)))
        if not allow_partial:
            raise RuntimeError(str(len(missing)) + " requested Table 1 cells are missing")
    return rows, summaries, average_rows


def run_table1(datasets=None, methods=None, seeds=None, output_dir="outputs/paper",
               ckpt_root=None, quick=False, allow_partial=False):
    methods = QUICK_METHODS if quick else (methods or METHODS)
    seeds = QUICK_SEEDS if quick else (seeds or SEEDS)
    datasets = datasets or list(_DATASET_CONFIGS)
    if quick:
        output_dir = "outputs/quick"
    cells = [(m, d, s) for m in methods for d in datasets for s in seeds]
    print("Table 1 cells (" + str(len(cells)) + "):")
    for method, dataset, seed in cells:
        print("  " + method + "/" + dataset + "/seed=" + str(seed))
    for method, dataset, seed in cells:
        run_dir = Path(output_dir) / (method + "_" + dataset + "_seed=" + str(seed))
        if (run_dir / "metrics.json").exists():
            print("Finished cell found; skipping: " + run_dir.name)
            continue
        cfg = TrainConfig(**asdict(get_config(_DATASET_CONFIGS[dataset])))
        cfg.method, cfg.seed, cfg.num_seeds = method, seed, 1
        cfg.run_name, cfg.output_dir, cfg.plateau_early_stop = run_dir.name, output_dir, False
        if quick:
            cfg.epochs = min(cfg.epochs, 2)
        if ckpt_root is not None:
            cfg.ckpt_root = ckpt_root
        cfg.resume = bool(find_latest_ckpt(cfg, run_dir))
        train_main(cfg)
    _, _, averages = aggregate(output_dir, methods, datasets, seeds, allow_partial)
    with (Path(output_dir) / "table1_results.json").open("w") as handle:
        json.dump({"meta": _collect_repro_meta(cfg) if "cfg" in locals() else {},
                   "methods": methods, "datasets": datasets, "seeds": seeds,
                   "table1_avg": averages}, handle, indent=2, default=str)
    return averages


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run and aggregate the Table 1 matrix.")
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--datasets", "--dataset", nargs="+", choices=list(_DATASET_CONFIGS))
    parser.add_argument("--output-dir", "--output_dir", default="outputs/paper")
    parser.add_argument("--ckpt-root")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--quick", action="store_true", help="Use the former 3-method, seed-0 2-epoch smoke matrix in outputs/quick.")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    methods = QUICK_METHODS if args.quick else (args.methods or METHODS)
    seeds = QUICK_SEEDS if args.quick else (args.seeds or SEEDS)
    output_dir = "outputs/quick" if args.quick else args.output_dir
    try:
        if args.aggregate_only:
            aggregate(output_dir, methods, args.datasets, seeds, args.allow_partial)
        else:
            run_table1(args.datasets, args.methods, args.seeds, output_dir, args.ckpt_root,
                       args.quick, args.allow_partial)
    except RuntimeError as error:
        print("ERROR: " + str(error), file=sys.stderr)
        sys.exit(1)
