"""Paired comparisons over matching seeds within one dataset."""
import argparse
import csv
from pathlib import Path

from scipy.stats import ttest_rel


def compare(path, dataset, metric, seeds):
    if len(set(seeds)) < 3:
        raise ValueError("At least three paired seeds are required")
    with Path(path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    lookup = {(r["method"], int(r["seed"])): r for r in rows if r["dataset"] == dataset}
    try:
        a, b = ([float(lookup[(m, s)][metric]) for s in seeds] for m in ("simclr", "cir"))
    except (KeyError, ValueError) as exc:
        raise ValueError("Missing paired seed or metric") from exc
    return ttest_rel(a, b)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--metric", default="itg_drop")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = p.parse_args()
    print(compare(a.csv, a.dataset, a.metric, a.seeds))
