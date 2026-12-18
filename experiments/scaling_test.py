"""Compare methods across backbone sizes and seeds."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.run_table1 import _DATASET_CONFIGS
from experiments.configs import get_config
from experiments.train import main as train_main
import json
import csv


def run_scaling_test(dataset, backbones, seeds, epochs, output_dir):
    rows = []
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    for backbone in backbones:
        for method in ("simclr", "cir"):
            for seed in seeds:
                cfg = get_config(_DATASET_CONFIGS[dataset])
                cfg.backbone, cfg.method, cfg.seed, cfg.epochs = backbone, method, seed, epochs
                cfg.run_name = f"{backbone}_{method}_{seed}"
                cfg.output_dir = str(root)
                train_main(cfg)
                data = json.loads((root / cfg.run_name / "metrics.json").read_text())
                rows.append(dict(backbone=backbone, method=method, seed=seed,
                                 eval_loss=data["final"]["eval_loss"]))
    with (root / "scaling.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["backbone", "method", "seed", "eval_loss"])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=list(_DATASET_CONFIGS), default="colored_mnist")
    p.add_argument("--backbones", nargs="+", default=["resnet18", "resnet50"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--output-dir", default="outputs/scaling")
    a = p.parse_args()
    run_scaling_test(a.dataset, a.backbones, a.seeds, a.epochs, a.output_dir)
