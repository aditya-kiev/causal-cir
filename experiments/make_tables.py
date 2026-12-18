"""Generate LaTeX tables from recorded CSV data."""
import argparse
import csv
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def make_tables(results_dir, out_dir):
    root, out = Path(results_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    source = root / "results_by_dataset_summary.csv"
    rows = list(csv.DictReader(source.open(newline=""))) if source.exists() else []
    datasets = sorted({r["dataset"] for r in rows}) or [
        "scm_independent", "scm_causal_chain", "scm_confounded", "colored_mnist", "waterbirds"]
    for dataset in datasets:
        metric = "acs" if dataset.startswith("scm") else "itg_drop"
        lines = [r"\begin{tabular}{lrr}", r"Method & Mean & Seeds \\", r"\hline"]
        selected = [r for r in rows if r["dataset"] == dataset]
        for row in selected:
            value = row.get(metric + "_mean") or "TODO"
            lines.append(row["method"].replace("_", r"\_") + " & " + value + " & " + row["n_seeds"] + r" \\")
        if not selected:
            lines.append(r"TODO & TODO & TODO \\")
        lines.append(r"\end{tabular}")
        (out / f"table1_{dataset}.tex").write_text("\n".join(lines), encoding="utf8")
    ablation = root / "ablation.csv"
    ab = list(csv.DictReader(ablation.open(newline=""))) if ablation.exists() else []
    lines = [r"\begin{tabular}{ll}", r"Method & Value \\", r"\hline"]
    lines += [r"TODO & TODO \\"] if not ab else [
        str(r.get("method", "TODO")).replace("_", r"\_") + " & " +
        str(r.get("value", "TODO")) + r" \\" for r in ab]
    (out / "table2_ablation.tex").write_text("\n".join(lines + [r"\end{tabular}"]), encoding="utf8")
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    manifest = dict(commit=git.stdout.strip() if git.returncode == 0 else None,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    n_seeds={r["dataset"] + "/" + r["method"]: r["n_seeds"] for r in rows},
                    config_hashes={})
    import hashlib
    for path in root.glob("*/config.json"):
        manifest["config_hashes"][path.parent.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out / "results_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default="outputs/paper")
    p.add_argument("--out-dir", default="paper/tables")
    a = p.parse_args()
    make_tables(a.results_dir, a.out_dir)
