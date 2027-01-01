"""Is one fingertip really better than another, or was it luck?

Scores come from a handful of scattered pulls. The ranges here say how far a
score could be from its true value, and a difference counts only if its whole
range lies on one side of zero.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .scoring import score

Pulls = Mapping[str, Sequence[float]]
CONFIDENCE = 0.95
# Identical readings do not mean that the next pull would be identical too.
LEAST_SCATTER = 0.02  # Of the target force.
_DRAWS = 20_000


@dataclass(frozen=True)
class Range:
    value: float
    low: float
    high: float


class Comparison:
    """Fingertips pulled in the same check, with the same fabrics."""

    def __init__(self, tips: Mapping[Hashable, Pulls], target_force: float, worst_weight: float):
        self._value = {who: score(p, target_force, worst_weight).total for who, p in tips.items()}
        self._draws = _draws(tips, target_force, worst_weight)

    def score(self, who: Hashable) -> Range:
        return _range(self._value[who], self._draws[who], 1 - CONFIDENCE)

    def lead(self, a: Hashable, b: Hashable, chances: int = 1) -> Range:
        """How much higher `a` scores than `b`.

        The more designs are compared and the more often the results are looked at, the
        more `chances` luck has to produce a difference, and the wider the range gets.
        """
        draws = self._draws[a] - self._draws[b]
        return _range(self._value[a] - self._value[b], draws, (1 - CONFIDENCE) / chances)


def more_pulls(gap: Range, pulls: int) -> int | None:
    """Extra pulls per fabric that would settle an unclear `gap` if it stays as it is."""
    if gap.value == 0:
        return None
    reach = gap.value - gap.low if gap.value > 0 else gap.high - gap.value
    return max(1, math.ceil(pulls * (reach / abs(gap.value)) ** 2) - pulls)


def _range(value: float, draws: np.ndarray, error: float) -> Range:
    low, high = np.quantile(draws, [error / 2, 1 - error / 2])
    return Range(value, min(value, float(low)), max(value, float(high)))


def _draws(tips: Mapping[Hashable, Pulls], target: float, weight: float) -> dict:
    """Plausible true scores of each fingertip."""
    rng = np.random.default_rng(0)
    fabrics = list(next(iter(tips.values())))
    means: dict[Hashable, list[np.ndarray]] = {who: [] for who in tips}
    for fabric in fabrics:
        forces = {who: np.asarray(pulls[fabric], float) / target for who, pulls in tips.items()}
        scatter = _scatter(list(forces.values()), rng)
        for who, held in forces.items():
            spread = np.maximum(scatter * held.mean(), LEAST_SCATTER)
            # Far above the target, no scatter brings the score below 1.
            middle = held.mean() if held.min() >= 1 else np.minimum(held, 1).mean()
            shift = spread * rng.standard_normal(_DRAWS) / math.sqrt(len(held))
            means[who].append(np.clip(middle + shift, 0, 1))
    return {
        who: (1 - weight) * np.mean(rows, axis=0) + weight * np.min(rows, axis=0)
        for who, rows in means.items()
    }


def _scatter(groups: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Plausible scatter of pulls on one fabric, relative to the average force.

    A few pulls say little about their own scatter, so all fingertips share one estimate
    per fabric. Fabrics are kept apart: one may scatter far more than the others, and if
    that is the weakest one, it decides half of the score.
    """
    # Pulls stopped at the target all read the same and say nothing about scatter.
    telling = [g for g in groups if g.mean() > 0 and not (g.min() >= 1 and np.ptp(g) == 0)]
    freedom = sum(len(g) - 1 for g in telling)
    if not freedom:
        unknown = math.inf if min(len(g) for g in groups) < 2 else 0.0
        return np.full(_DRAWS, unknown)
    squares = sum(float(((g / g.mean() - 1) ** 2).sum()) for g in telling)
    return np.sqrt(squares / rng.chisquare(freedom, _DRAWS))
