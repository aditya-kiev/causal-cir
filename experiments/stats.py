"""Paired, seed-level comparisons for experiment reporting."""

from math import sqrt
from typing import Mapping
import argparse
import csv
import json

import numpy as np
from scipy.stats import t


def paired_comparison(treatment: Mapping[int, float], baseline: Mapping[int, float]) -> dict:
    """Compare matched seeds; CI uses a Student t distribution with n-1 df.

    Unmatched observations are reported, not silently treated as paired.
    At least three finite pairs are required for an interval and effect size.
    """
    common = sorted(set(treatment) & set(baseline))
    pairs = [(seed, float(treatment[seed]), float(baseline[seed])) for seed in common]
    if any(not np.isfinite(a) or not np.isfinite(b) for _, a, b in pairs):
        raise ValueError("paired observations must be finite")
    deltas = np.array([a - b for _, a, b in pairs], dtype=float)
    n = len(pairs)
    result = {
        "pairs": [{"seed": seed, "treatment": a, "baseline": b, "delta": a-b}
                  for seed, a, b in pairs],
        "unmatched_treatment_seeds": sorted(set(treatment) - set(baseline)),
        "unmatched_baseline_seeds": sorted(set(baseline) - set(treatment)),
        "n": n, "mean_delta": float(deltas.mean()) if n else None,
        "ci_low": None, "ci_high": None, "cohens_dz": None,
    }
    if n >= 3:
        sd = float(deltas.std(ddof=1))
        margin = float(t.ppf(0.975, n - 1)) * sd / sqrt(n)
        result["ci_low"] = result["mean_delta"] - margin
        result["ci_high"] = result["mean_delta"] + margin
        if sd > 0:
            result["cohens_dz"] = result["mean_delta"] / sd
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed-paired CIR comparisons from per-seed CSV rows.")
    parser.add_argument("input", help="CSV with dataset, method, seed and metric columns")
    parser.add_argument("--metric", required=True)
    parser.add_argument("--output", required=True, help="Output JSON, including raw matched observations")
    args = parser.parse_args()
    with open(args.input, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    grouped = {}
    for row in rows:
        key = (row["dataset"], row["method"])
        seed = int(row["seed"])
        if seed in grouped.setdefault(key, {}):
            raise ValueError(f"duplicate seed {seed} for {key}")
        if row[args.metric] == "":
            raise ValueError(f"missing {args.metric} for {key}, seed {seed}")
        grouped[key][seed] = float(row[args.metric])
    results = []
    for dataset in sorted({key[0] for key in grouped}):
        cir = grouped.get((dataset, "cir"))
        if cir is None:
            continue
        for _, method in sorted(key for key in grouped if key[0] == dataset and key[1] != "cir"):
            results.append({"dataset": dataset, "metric": args.metric, "method": "cir",
                            "baseline": method, **paired_comparison(cir, grouped[(dataset, method)])})
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
