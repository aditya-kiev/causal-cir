import pytest

from experiments.select_lambda import select, validate_complete_sweep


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


def test_final_selection_requires_the_registered_grid_and_all_seeds():
    rows = [dict(dataset="scm_independent", method="cir", coefficient=weight,
                 seed=seed, val_metric=0.5)
            for weight in (0.005, 0.01, 0.05, 0.1, 0.5) for seed in range(5)]
    validate_complete_sweep(rows)
    with pytest.raises(ValueError, match="grid|seed"):
        validate_complete_sweep(rows[:-1])
    with pytest.raises(ValueError, match="grid|seed"):
        validate_complete_sweep([row for row in rows if row["coefficient"] != 0.5])
