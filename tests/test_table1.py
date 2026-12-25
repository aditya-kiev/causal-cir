import json
from dataclasses import asdict
import numpy as np
import pytest
from experiments.run_table1 import METHODS, SEEDS, _DATASET_CONFIGS, aggregate, run_table1
from experiments.configs import get_config


def _config(root, method, dataset, seed):
    cfg = get_config(_DATASET_CONFIGS[dataset])
    cfg.method, cfg.seed, cfg.num_seeds = method, seed, 1
    cfg.run_name = f"{method}_{dataset}_seed={seed}"
    cfg.output_dir = str(root)
    return asdict(cfg)


def test_defaults():
    assert len(METHODS) == 6 and SEEDS == [0, 1, 2]
    assert len(_DATASET_CONFIGS) == 5


def test_seed_summary(tmp_path):
    for seed, acc in enumerate([0.8, 0.6]):
        path = tmp_path / f"simclr_colored_mnist_seed={seed}"
        path.mkdir()
        (path / "metrics.json").write_text(json.dumps({"completed": True,
            "meta": {"config": _config(tmp_path, "simclr", "colored_mnist", seed)},
            "final": {"itg": {"acc_corr": acc, "acc_interv": acc / 2}}}))
    _, rows = aggregate(tmp_path, ["simclr"], ["colored_mnist"], [0, 1])
    assert rows[0]["n_seeds"] == 2
    assert rows[0]["acc_corr_std"] == pytest.approx(np.std([0.8, 0.6], ddof=1))
    with pytest.raises(RuntimeError):
        aggregate(tmp_path, ["simclr"], ["colored_mnist"], [0, 1, 2])


def test_dry_run(tmp_path):
    run_table1(["scm_confounded"], ["simclr"], [0], tmp_path, dry_run=True)
    assert not list(tmp_path.iterdir())


def test_aggregate_reads_causal_nuisance_and_residual_rms(tmp_path):
    path = tmp_path / "cir_scm_independent_seed=0"
    path.mkdir()
    (path / "metrics.json").write_text(json.dumps({"completed": True,
        "meta": {"config": _config(tmp_path, "cir", "scm_independent", 0)},
        "cir_stats": [{"resid_rms": 0.4}],
        "final": {"acs": {"acs": 0.2}, "acs_causal": 0.2, "acs_nuisance": 0.3}}))
    rows, summary = aggregate(tmp_path, ["cir"], ["scm_independent"], [0])
    assert rows[0]["acs_nuisance"] == 0.3
    assert summary[0]["resid_rms_final_mean"] == 0.4


def test_full_run_requires_validation_selected_weights(tmp_path, monkeypatch):
    from experiments import run_table1 as runner

    def fail_if_started(cfg):
        pytest.fail("training started without validation-selected weights")

    monkeypatch.setattr(runner, "train_main", fail_if_started)
    with pytest.raises(ValueError, match="selected"):
        runner.run_table1(["scm_independent"], ["cir"], [0], tmp_path)


def test_selected_weight_is_applied_to_final_config(tmp_path, monkeypatch):
    from experiments import run_table1 as runner
    seen = []

    def fake_train(cfg):
        seen.append(cfg.hsic_lambda)
        directory = tmp_path / cfg.run_name
        directory.mkdir()
        (directory / "metrics.json").write_text(json.dumps({"completed": True,
            "meta": {"config": asdict(cfg)}, "final": {}}))

    monkeypatch.setattr(runner, "train_main", fake_train)
    runner.run_table1(["scm_independent"], ["cir"], [0], tmp_path,
                      selected_hparams={"scm_independent": {"cir": 0.1}})
    assert seen == [0.1]


def test_ablation_table_reads_validation_metric(tmp_path):
    from experiments.make_tables import make_tables
    source = tmp_path / "runs"
    source.mkdir()
    (source / "ablation.csv").write_text(
        "method,value,val_metric\ncir,0.1,0.75\n", encoding="utf-8")
    output = tmp_path / "tables"
    make_tables(source, output)
    text = (output / "table2_ablation.tex").read_text(encoding="utf-8")
    assert "Validation score" in text
    assert "0.75" in text


def test_final_runner_rejects_mismatched_completed_run(tmp_path, monkeypatch):
    from experiments import run_table1 as runner
    path = tmp_path / "cir_scm_independent_seed=0"
    path.mkdir()
    metrics = path / "metrics.json"
    metrics.write_text(json.dumps({"completed": True, "meta": {"config": {"hsic_lambda": 99}}}))
    original = metrics.read_bytes()
    monkeypatch.setattr(runner, "train_main", lambda cfg: pytest.fail("must not retrain"))
    with pytest.raises(RuntimeError, match="failed"):
        runner.run_table1(["scm_independent"], ["cir"], [0], tmp_path,
                          selected_hparams={"scm_independent": {"cir": 0.1}})
    assert metrics.read_bytes() == original
    assert "configuration mismatch" in (tmp_path / "failed_runs.csv").read_text()


def test_aggregation_rejects_different_seed_configs(tmp_path):
    for seed in (0, 1):
        path = tmp_path / f"cir_scm_independent_seed={seed}"
        path.mkdir()
        cfg = _config(tmp_path, "cir", "scm_independent", seed)
        if seed:
            cfg["lr"] *= 2
        (path / "metrics.json").write_text(json.dumps({"completed": True,
            "meta": {"config": cfg}, "final": {"acs": {"acs": 0.2}}}))
    with pytest.raises(ValueError, match="configuration"):
        aggregate(tmp_path, ["cir"], ["scm_independent"], [0, 1])
