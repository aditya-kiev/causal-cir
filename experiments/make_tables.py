"""Generate LaTeX tables from recorded CSV data."""
import argparse
import csv
import hashlib
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def make_tables(results_dir, out_dir):
    root, out = Path(results_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    source = root / "results_by_dataset_summary.csv"
    if source.exists():
        with source.open(newline="") as f:
            rows = list(csv.DictReader(f))
    else:
        rows = []
    datasets = sorted({r["dataset"] for r in rows}) or [
        "scm_independent", "scm_causal_chain", "scm_confounded", "colored_mnist", "waterbirds"]
    slash = chr(92)
    for dataset in datasets:
        metrics = (["acs"] if dataset.startswith("scm") else
                   ["acc_corr", "acc_interv", "itg_drop"] +
                   (["acc_anti"] if dataset == "colored_mnist" else ["acc_worst_group"]))
        escape = lambda s: s.replace("_", slash + "_")
        lines = [slash + "begin{tabular}{l" + "r" * (len(metrics) + 1) + "}",
                 "Method & Seeds & " + " & ".join(map(escape, metrics)) + " " + slash * 2,
                 slash + "hline"]
        selected = [r for r in rows if r["dataset"] == dataset]
        for row in selected:
            cells = [escape(row["method"]), row["n_seeds"]]
            for metric in metrics:
                mean, std = row.get(metric + "_mean"), row.get(metric + "_std")
                cells.append(("%.4g" % float(mean) + (" $" + slash + "pm$ " + "%.3g" % float(std) if std and math.isfinite(float(std)) else ""))
                             if mean else "TODO")
            lines.append(" & ".join(cells) + " " + slash * 2)
        if not selected:
            lines.append(" & ".join(["TODO"] * (len(metrics) + 2)) + " " + slash * 2)
        lines.append(slash + "end{tabular}")
        (out / f"table1_{dataset}.tex").write_text("\n".join(lines), encoding="utf8")
    ablation = root / "ablation.csv"
    if ablation.exists():
        with ablation.open(newline="") as f:
            ab = list(csv.DictReader(f))
    else:
        ab = []
    lines = [slash + "begin{tabular}{lll}", "Method & Value & Validation score " + slash * 2, slash + "hline"]
    lines += ["TODO & TODO & TODO " + slash * 2] if not ab else [
        str(r.get("method", "TODO")).replace("_", slash + "_") + " & " +
        str(r.get("value", "TODO")) + " & " + str(r.get("val_metric", "TODO")) + " " + slash * 2 for r in ab]
    (out / "table2_ablation.tex").write_text("\n".join(lines + [slash + "end{tabular}"]), encoding="utf8")
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    manifest = dict(commit=git.stdout.strip() if git.returncode == 0 else None,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    n_seeds={r["dataset"] + "/" + r["method"]: r["n_seeds"] for r in rows},
                    config_hashes={})
    for path in root.glob("*/config.json"):
        manifest["config_hashes"][path.parent.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out / "results_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default="outputs/paper")
    p.add_argument("--out-dir", default="paper/tables")
    a = p.parse_args()
    make_tables(a.results_dir, a.out_dir)
