import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.run_table1 import METHODS, SEEDS, _DATASET_CONFIGS, aggregate


def test_paper_matrix_defaults_have_75_cells():
    assert len(METHODS) == 5
    assert SEEDS == [0, 1, 2]
    assert len(METHODS) * len(_DATASET_CONFIGS) * len(SEEDS) == 75


def _metrics(root, name, corr, uncorr):
    path = root / name
    path.mkdir()
    (path / "metrics.json").write_text(json.dumps({
        "acc_corr": [corr], "acc_uncorr": [uncorr],
        "itg_drop": [(corr - uncorr) / corr * 100],
    }))


def test_disk_aggregation_from_separate_run_directories(tmp_path):
    _metrics(tmp_path, "simclr_colored_mnist_seed=0", 0.8, 0.4)
    _metrics(tmp_path, "simclr_colored_mnist_seed=1", 0.6, 0.5)
    _, summary, average = aggregate(tmp_path, ["simclr"], ["colored_mnist"], [0, 1])
    row = summary[0]
    assert row["n_seeds"] == 2
    assert row["acc_corr_mean"] == 0.7
    assert row["acc_uncorr_mean"] == 0.45
    assert average[0]["itg_drop_mean"] == row["itg_drop_mean"]
    assert (tmp_path / "results_by_dataset.csv").exists()


def test_disk_aggregation_reports_missing_cells(tmp_path):
    _metrics(tmp_path, "simclr_colored_mnist_seed=0", 0.8, 0.4)
    with pytest.raises(RuntimeError, match="1 requested"):
        aggregate(tmp_path, ["simclr"], ["colored_mnist"], [0, 1])
