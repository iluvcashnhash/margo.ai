import numpy as np
import pytest

from margo_ai.compare import difference, more_pulls, score_range

T, W = 50, 0.5


def pulls(means, scatter, n, rng):
    return {
        str(i): list(mean * np.maximum(0, 1 + scatter * rng.standard_normal(n)))
        for i, mean in enumerate(means)
    }


@pytest.mark.parametrize("means", [[30, 25, 35], [48, 50, 46]])
@pytest.mark.parametrize("scatter", [0.06, 0.2])
def test_equal_fingertips_are_rarely_told_apart(means, scatter, monkeypatch):
    monkeypatch.setattr("margo_ai.compare._DRAWS", 4000)  # Enough here, and faster.
    rng = np.random.default_rng(3)
    wrong = sum(
        difference(pulls(means, scatter, 5, rng), pulls(means, scatter, 5, rng), T, W).low > 0
        for _ in range(200)
    )
    assert wrong <= 200 * 0.06


def test_a_large_difference_is_seen():
    rng = np.random.default_rng(3)
    better, worse = pulls([45, 45], 0.1, 5, rng), pulls([25, 25], 0.1, 5, rng)
    assert difference(better, worse, T, W).low > 0
    assert difference(worse, better, T, W).high < 0


def test_range_contains_the_score_and_shrinks_with_more_pulls():
    few = score_range({"a": [20, 30, 25], "b": [30, 35, 25]}, T, W)
    many = score_range({"a": [20, 30, 25] * 5, "b": [30, 35, 25] * 5}, T, W)
    assert few.value == many.value == pytest.approx(0.525)
    assert few.low < many.low < few.value < many.high < few.high


def test_a_single_pull_settles_nothing():
    gap = difference({"a": [45]}, {"a": [10]}, T, W)
    assert gap.low < 0 < gap.high


def test_always_reaching_the_target_is_certain():
    found = score_range({"a": [50, 60, 55]}, T, W)
    assert (found.low, found.value, found.high) == (1, 1, 1)


def test_more_comparisons_need_more_evidence():
    a, b = {"a": [30, 34, 32]}, {"a": [25, 30, 28]}
    assert difference(a, b, T, W, 3).low < difference(a, b, T, W).low


def test_advice_on_more_pulls():
    gap = difference({"a": [30, 36, 33]}, {"a": [28, 34, 31]}, T, W)
    extra = more_pulls(gap, 3)
    assert extra >= 1
    same = difference({"a": [30, 36]}, {"a": [30, 36]}, T, W)
    assert more_pulls(same, 2) is None
