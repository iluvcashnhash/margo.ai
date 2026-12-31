"""Turn measured pull forces into one number the optimizer can compare."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Score:
    total: float
    mean: float
    worst: float
    worst_fabric: str
    per_fabric: dict[str, float]


def score(pulls: Mapping[str, Sequence[float]], target_force: float, worst_weight: float) -> Score:
    """Score each fabric from 0 to 1, then mix the average with the worst fabric.

    A plain average hides a fabric that always slips, so the worst one counts
    separately. A pull at or above the target force scores 1.
    """
    if not pulls or not all(pulls.values()):
        raise ValueError("every fabric needs at least one pull")
    per_fabric = {
        fabric: sum(min(force / target_force, 1.0) for force in forces) / len(forces)
        for fabric, forces in pulls.items()
    }
    mean = sum(per_fabric.values()) / len(per_fabric)
    worst_fabric = min(per_fabric, key=per_fabric.__getitem__)
    worst = per_fabric[worst_fabric]
    total = (1 - worst_weight) * mean + worst_weight * worst
    return Score(total, mean, worst, worst_fabric, per_fabric)
