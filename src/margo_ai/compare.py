"""Is one fingertip really better than another, or was it luck?

Scores come from a handful of scattered pulls. The ranges here say how far a
score could be from its true value, and a difference counts only if its whole
range lies on one side of zero.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .scoring import score

Pulls = Mapping[str, Sequence[float]]
CONFIDENCE = 0.95
_DRAWS = 20_000


@dataclass(frozen=True)
class Range:
    value: float
    low: float
    high: float


def score_range(pulls: Pulls, target_force: float, worst_weight: float) -> Range:
    value = score(pulls, target_force, worst_weight).total
    return _range(value, _draws([pulls], target_force, worst_weight)[0], 1 - CONFIDENCE)


def difference(
    a: Pulls, b: Pulls, target_force: float, worst_weight: float, comparisons: int = 1
) -> Range:
    """How much higher `a` scores than `b`.

    With several designs compared to the same fingertip, one of them is more
    likely to look better by chance, so `comparisons` widens the range.
    """
    value = score(a, target_force, worst_weight).total - score(b, target_force, worst_weight).total
    draws = _draws([a, b], target_force, worst_weight)
    return _range(value, draws[0] - draws[1], (1 - CONFIDENCE) / comparisons)


def more_pulls(gap: Range, pulls: int) -> int | None:
    """Extra pulls per fabric that would settle an unclear `gap` if it stays as it is."""
    if gap.value == 0:
        return None
    reach = gap.value - gap.low if gap.value > 0 else gap.high - gap.value
    return max(1, math.ceil(pulls * (reach / abs(gap.value)) ** 2) - pulls)


def _range(value: float, draws: np.ndarray, error: float) -> Range:
    low, high = np.quantile(draws, [error / 2, 1 - error / 2])
    return Range(value, min(value, float(low)), max(value, float(high)))


def _draws(tips: list[Pulls], target_force: float, worst_weight: float) -> list[np.ndarray]:
    """Plausible true scores of each fingertip."""
    held = [
        [np.minimum(np.asarray(forces, float) / target_force, 1) for forces in pulls.values()]
        for pulls in tips
    ]
    # Three pulls say little about their own scatter, so all fabrics share one estimate.
    # Fabrics that always reached the target show none and would make it look too small.
    scattered = [h for pulls in held for h in pulls if h.min() < 1]
    freedom = sum(len(h) - 1 for h in scattered)
    squares = sum(float(((h - h.mean()) ** 2).sum()) for h in scattered)
    rng = np.random.default_rng(0)
    # Without a single repeated pull the scatter is unknown: anything is plausible.
    spread = (
        np.sqrt(squares / rng.chisquare(freedom, _DRAWS)) if freedom else np.full(_DRAWS, math.inf)
    )
    found = []
    for pulls in held:
        means = []
        for h in pulls:
            if h.min() >= 1:
                means.append(np.ones(_DRAWS))
                continue
            shift = spread * rng.standard_normal(_DRAWS) / math.sqrt(len(h))
            means.append(np.clip(h.mean() + shift, 0, 1))
        table = np.array(means)
        found.append((1 - worst_weight) * table.mean(axis=0) + worst_weight * table.min(axis=0))
    return found
