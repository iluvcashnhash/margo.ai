import pytest

from margo_ai.scoring import score


def test_one_failed_fabric_pulls_the_score_down():
    pulls = {name: [60.0, 55.0] for name in "abcdef"} | {"jeans": [0.0, 0.0]}
    result = score(pulls, target_force=50, worst_weight=0.5)
    assert result.mean == pytest.approx(6 / 7)
    assert (result.worst, result.worst_fabric) == (0.0, "jeans")
    assert result.total == pytest.approx(0.5 * 6 / 7)
    assert result.per_fabric["a"] == 1.0


def test_partial_hold_counts_partially():
    result = score({"a": [25.0, 50.0]}, target_force=50, worst_weight=0)
    assert result.total == pytest.approx(0.75)


def test_no_pulls_is_an_error():
    with pytest.raises(ValueError):
        score({"a": []}, target_force=50, worst_weight=0.5)
