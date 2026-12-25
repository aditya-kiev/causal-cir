import csv
import json
import torch

from experiments import train_ablation
from experiments.configs import get_config


def test_sweep_uses_selection_only_and_writes_validation_metric(tmp_path, monkeypatch):
    cfg = get_config("config_cir_scm_a")

    def fake_train(run):
        assert run.selection_only
        path = tmp_path / run.run_name
        path.mkdir()
        (path / "metrics.json").write_text(json.dumps({
            "completed": True,
            "final": {"val_metric": 0.75, "eval_loss": 99.0,
                      "itg": {"acc_interv": -1000.0}},
        }))

    monkeypatch.setattr(train_ablation, "train_main", fake_train)
    rows = train_ablation.run_sweep(cfg, "hsic_lambda", [0.01], tmp_path, [0])
    assert rows[0]["val_metric"] == 0.75
    assert rows[0]["coefficient"] == 0.01
    assert not any(key.startswith("acc_") for key in rows[0])


def test_scm_selection_uses_distinct_seed_and_nuisance(monkeypatch):
    from experiments import train
    seen = {}

    def fake_acs(*args, **kwargs):
        seen.update(kwargs)
        return {"acs": 0.31}

    monkeypatch.setattr(train, "average_causal_sensitivity", fake_acs)
    cfg = get_config("config_cir_scm_a")
    cfg.seed = 4
    assert train.selection_metric(cfg, object(), object(), None, None) == 0.31
    assert seen["seed"] == 100004
    assert seen["target"] == "nuisance"


def test_colored_selection_uses_disjoint_train_images_without_test(monkeypatch):
    from experiments import train

    class FakeColored(torch.utils.data.Dataset):
        def __init__(self, root, split, p_corr, seed, **kwargs):
            assert split == "train", "selection must never construct the test split"
            self.p_corr = p_corr

        def __len__(self):
            return 100

        def __getitem__(self, idx):
            return torch.zeros(3, 32, 32), idx % 10, 0

    monkeypatch.setattr(train, "ColoredMNIST", FakeColored)
    cfg = get_config("config_cir_cmnist")
    cfg.selection_only = True
    cfg.cmnist_val_size = 20
    cfg.batch_size = 4
    cfg.num_workers = 0
    _, train_loader, probe, test_loaders, _, _ = train.build_dataloaders(cfg)
    assert test_loaders is None
    train_indices = set(train_loader.dataset.base.indices)

    def fake_probe(encoder, train_loader, environments, **kwargs):
        val = environments["interv"].dataset.base
        assert val.dataset.p_corr == 0.0
        assert train_indices.isdisjoint(val.indices)
        assert set(probe.dataset.base.indices).isdisjoint(val.indices)
        return {"acc_interv": 0.42}

    monkeypatch.setattr(train, "invariance_to_spurious_correlation", fake_probe)
    assert train.selection_metric(cfg, None, None, probe, torch.device("cpu")) == 0.42


def test_scm_selection_only_finishes_with_validation_metric(tmp_path):
    from experiments.train import main
    cfg = get_config("config_cir_scm_a")
    cfg.dataset, cfg.device, cfg.num_workers = "scm", "cpu", 0
    cfg.backbone, cfg.proj_hidden_dim, cfg.proj_out_dim, cfg.rff_dim = "small_cnn", 32, 16, 16
    cfg.epochs, cfg.eval_every, cfg.batch_size = 1, 1, 4
    cfg.scm_train_size, cfg.scm_val_size, cfg.acs_n_samples = 8, 4, 4
    cfg.ckpt_every, cfg.amp, cfg.selection_only = 1000, False, True
    cfg.output_dir, cfg.run_name = str(tmp_path), "selection_only"
    main(cfg)
    payload = json.loads((tmp_path / cfg.run_name / "metrics.json").read_text())
    assert payload["completed"]
    assert 0 <= payload["final"]["val_metric"] <= 1
    assert "itg" not in payload["final"] and "acs" not in payload["final"]


def test_sweep_csv_preserves_earlier_invocations(tmp_path, monkeypatch):
    cfg = get_config("config_cir_scm_a")

    def fake_train(run):
        path = tmp_path / run.run_name
        path.mkdir()
        (path / "metrics.json").write_text(json.dumps({"completed": True,
                                                       "final": {"val_metric": 0.5}}))

    monkeypatch.setattr(train_ablation, "train_main", fake_train)
    train_ablation.run_sweep(cfg, "hsic_lambda", [0.01], tmp_path, [0])
    train_ablation.run_sweep(cfg, "hsic_lambda", [0.1], tmp_path, [0])
    with (tmp_path / "ablation.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert {float(row["coefficient"]) for row in rows} == {0.01, 0.1}
