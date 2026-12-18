"""Plot validation-selected ablation points."""
import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--output", default="pareto.pdf")
    a = p.parse_args()
    with open(a.csv, newline="") as f:
        rows = list(csv.DictReader(f))
    for method in sorted({r["method"] for r in rows}):
        group = [r for r in rows if r["method"] == method]
        plt.scatter([float(r["acc_corr"]) for r in group],
                    [float(r["acc_interv"]) for r in group], label=method)
    plt.xlabel("ID accuracy")
    plt.ylabel("OOD accuracy")
    if rows:
        plt.legend()
    plt.savefig(Path(a.output), bbox_inches="tight")


if __name__ == "__main__":
    main()
