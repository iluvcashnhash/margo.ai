import numpy as np
import pytest

from margo_ai.compare import Comparison, more_pulls

T, W = 50, 0.5


def pulls(means, scatter, n, rng):
    return {
        str(i): np.maximum(0, mean + sd * rng.standard_normal(n)).tolist()
        for i, (mean, sd) in enumerate(zip(means, scatter, strict=True))
    }


def lead(a, b, chances=1):
    return Comparison({"a": a, "b": b}, T, W).lead("a", "b", chances)


@pytest.mark.parametrize(
    "means, scatter",
    [
        ([30, 25, 35], [6, 5, 7]),
        ([48, 50, 46], [3, 3, 3]),
        # The weakest fabric decides half of the score and scatters the most.
        ([20, 40, 40], [10, 1, 1]),
        ([25, 35, 40], [7.5, 2, 2]),
    ],
)
def test_equal_fingertips_are_rarely_told_apart(means, scatter, monkeypatch):
    monkeypatch.setattr("margo_ai.compare._DRAWS", 3000)  # Enough here, and faster.
    rng = np.random.default_rng(3)
    wrong = sum(
        lead(pulls(means, scatter, 5, rng), pulls(means, scatter, 5, rng)).low > 0
        for _ in range(250)
    )
    assert wrong <= 250 * 0.05


def test_a_large_difference_is_seen():
    rng = np.random.default_rng(3)
    better, worse = pulls([45, 45], [4, 4], 5, rng), pulls([25, 25], [3, 3], 5, rng)
    assert lead(better, worse).low > 0
    assert lead(worse, better).high < 0


def test_range_contains_the_score_and_shrinks_with_more_pulls():
    few = Comparison({1: {"a": [20, 30, 25], "b": [30, 35, 25]}}, T, W).score(1)
    many = Comparison({1: {"a": [20, 30, 25] * 5, "b": [30, 35, 25] * 5}}, T, W).score(1)
    assert [few.value, many.value] == pytest.approx([0.525, 0.525])
    assert few.low < many.low < few.value < many.high < few.high


def test_a_single_pull_settles_nothing():
    gap = lead({"a": [45]}, {"a": [10]})
    assert gap.low < 0 < gap.high
    found = Comparison({1: {"a": [60]}}, T, W).score(1)
    assert found.low < 0.5


def test_far_above_the_target_is_certain_and_just_at_it_is_not():
    far = Comparison({1: {"a": [75, 80, 85]}}, T, W).score(1)
    assert far.low > 0.99
    close = Comparison({1: {"a": [50, 60, 55]}}, T, W).score(1)
    assert 0.8 < close.low < 1 == close.high


def test_identical_readings_are_not_taken_for_certainty():
    assert lead({"a": [31, 31]}, {"a": [30, 30]}).low < 0
    stopped = Comparison({1: {"a": [50, 50, 50]}}, T, W).score(1)
    assert 0.9 < stopped.low < 1


def test_zeros_are_allowed():
    gap = lead({"a": [0, 0, 0]}, {"a": [30, 33, 36]})
    assert gap.high < 0


def test_more_comparisons_need_more_evidence():
    a, b = {"a": [30, 34, 32]}, {"a": [25, 30, 28]}
    assert lead(a, b, 3).low < lead(a, b).low


def test_advice_on_more_pulls_is_about_right():
    a, b = {"a": [30, 36, 33]}, {"a": [27, 33, 30]}
    extra = more_pulls(lead(a, b), 3)
    assert lead(a, b).low < 0
    times = 1 + extra / 3
    enough, fewer = round(times * 1.5), max(1, round(times / 3))
    assert lead({"a": a["a"] * enough}, {"a": b["a"] * enough}).low > 0
    assert lead({"a": a["a"] * fewer}, {"a": b["a"] * fewer}).low < 0
    assert more_pulls(lead(a, a), 3) is None
