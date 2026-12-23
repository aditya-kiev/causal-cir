import pytest

from experiments.stats import paired_comparison


def test_paired_stats_preserve_values_and_use_sample_standard_deviation():
    result = paired_comparison({0: 2, 1: 4, 2: 7}, {0: 1, 1: 2, 2: 4, 3: 5})
    assert result["mean_delta"] == 2
    assert result["cohens_dz"] == 2
    assert result["ci_low"] == pytest.approx(-0.4841377, abs=1e-6)
    assert result["unmatched_baseline_seeds"] == [3]
    assert [p["delta"] for p in result["pairs"]] == [1, 2, 3]


def test_two_pairs_have_no_confidence_interval():
    result = paired_comparison({0: 2, 1: 4}, {0: 1, 1: 2})
    assert result["n"] == 2
    assert result["ci_low"] is None
    assert result["cohens_dz"] is None


def test_nonfinite_pairs_rejected():
    with pytest.raises(ValueError):
        paired_comparison({0: float("nan")}, {0: 1})
