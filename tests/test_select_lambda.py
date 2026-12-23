import pytest

from experiments.select_lambda import select


def test_selection_uses_validation_not_poisoned_test_data():
    rows = [
        dict(dataset="scm", method="cir", coefficient=weight, seed=seed,
             val_metric=score, test_metric=poison)
        for weight, score, poison in [(0.01, 0.8, -100), (0.1, 0.7, 100)]
        for seed in (0, 1, 2)
    ]
    assert select(rows) == {"scm": {"cir": 0.01}}


def test_selection_rejects_incomplete_and_duplicate_sweeps():
    row = dict(dataset="scm", method="cir", coefficient=0.01, seed=0, val_metric=0.5)
    with pytest.raises(ValueError, match="duplicate"):
        select([row, row])
    with pytest.raises(ValueError, match="incomplete"):
        select([row, {**row, "coefficient": 0.1, "seed": 1}])
