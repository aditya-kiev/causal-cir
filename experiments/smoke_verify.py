"""Run small pipeline checks. Outputs are verification only."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from experiments.configs import get_config
from experiments.train import main, build_dataloaders
from experiments.run_table1 import run_table1
from experiments.make_tables import make_tables
from losses.cir import CIRLoss
from data.waterbirds import WaterbirdsWrapper
from diagnostics.itg import invariance_to_spurious_correlation
from torch.utils.data import DataLoader


def run():
    torch.set_num_threads(2)
    root = Path("outputs/pipeline_verification")
    root.mkdir(parents=True, exist_ok=True)
    report = ["PIPELINE VERIFICATION, NOT RESULTS"]
    for dataset, config, count, epochs in [
        ("scm_confounded", "config_cir_scm_c", 128, 3),
        ("colored_mnist", "config_cir_cmnist", 2000, 1)]:
        for method in ("simclr", "cir"):
            cfg = get_config(config)
            cfg.method, cfg.device, cfg.num_workers = method, "cpu", 0
            cfg.backbone, cfg.pretrained = "small_cnn", False
            cfg.proj_hidden_dim, cfg.proj_out_dim, cfg.rff_dim = 64, 8, 16
            cfg.batch_size, cfg.epochs, cfg.eval_every = 64, epochs, epochs
            cfg.scm_train_size, cfg.scm_val_size = 128, 64
            cfg.cmnist_val_size, cfg.train_subset, cfg.acs_n_samples = 128, count, 16
            cfg.output_dir, cfg.run_name = str(root), f"{method}_{dataset}"
            cfg.amp = False
            if dataset == "scm_confounded" and method == "cir":
                _, train, _, _, _, _ = build_dataloaders(cfg)
                x1, x2, *_ = next(iter(train))
                z1 = x1.flatten(1)[:, :8].requires_grad_()
                z2 = x2.flatten(1)[:, :8].requires_grad_()
                loss = CIRLoss(rff_dim=16)(z1, z2)
                loss.backward()
                assert loss.item() > 0 and z1.grad.abs().sum() > 0
                report.append(f"SCM CIR penalty {loss.item():.6g}; gradient L1 {z1.grad.abs().sum().item():.6g}")
            main(cfg)
            m = json.loads((root / cfg.run_name / "metrics.json").read_text())
            assert m["completed"]
            if dataset == "scm_confounded":
                assert all(k in m["final"]["acs"] for k in ("concentration", "selectivity", "acs", "references"))
            else:
                assert all(k in m["final"]["itg"] for k in ("acc_corr", "acc_interv", "acc_anti"))
            report.append(f"{dataset} {method}: completed {epochs} epoch(s), held-out two-view loss")
    from tests.test_waterbirds import FakeWildsWaterbirds
    from models.encoder import Encoder
    with tempfile.TemporaryDirectory() as tmp:
        fake = FakeWildsWaterbirds(24, Path(tmp) / "images")
        ds = WaterbirdsWrapper(root=tmp, split="test", augment=False, resolution=32, dataset=fake)
        model = Encoder(backbone_name="small_cnn", proj_hidden_dim=32, proj_out_dim=8)
        loader = DataLoader(ds, batch_size=8)
        metrics = invariance_to_spurious_correlation(model, loader, {"test": loader}, waterbirds=True)
        assert all(k in metrics for k in ("acc_avg", "acc_worst_group", "itg_drop"))
        report.append("Fake Waterbirds group probe completed.")
    for _ in range(2):
        run_table1(["scm_confounded"], ["simclr"], [0], str(root / "runner"), budget="smoke")
    run_table1(["scm_confounded"], ["simclr"], [0], str(root / "runner"), budget="smoke", dry_run=True)
    make_tables(root / "missing", root / "tables")
    report.append("Runner completed and skipped on repeat; missing-data tables generated.")
    Path("docs/smoke_test_report.md").write_text("\n\n".join(report), encoding="utf8")


if __name__ == "__main__":
    run()
