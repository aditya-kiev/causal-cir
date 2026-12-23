import json
import numpy as np
import pytest
from experiments.run_table1 import METHODS, SEEDS, _DATASET_CONFIGS, aggregate, run_table1


def test_defaults():
    assert len(METHODS) == 6 and SEEDS == [0, 1, 2]
    assert len(_DATASET_CONFIGS) == 5


def test_seed_summary(tmp_path):
    for seed, acc in enumerate([0.8, 0.6]):
        path = tmp_path / f"simclr_colored_mnist_seed={seed}"
        path.mkdir()
        (path / "metrics.json").write_text(json.dumps({"completed": True,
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
        "cir_stats": [{"resid_rms": 0.4}],
        "final": {"acs": {"acs": 0.2}, "acs_causal": 0.2, "acs_nuisance": 0.3}}))
    rows, summary = aggregate(tmp_path, ["cir"], ["scm_independent"], [0])
    assert rows[0]["acs_nuisance"] == 0.3
    assert summary[0]["resid_rms_final_mean"] == 0.4
