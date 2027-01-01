"""A check: fresh pulls for the best designs and the fingertip already in use.

The search picks its winner from noisy pulls, so luck makes the winner look
better than it is. A check pulls a few designs again and judges them only by
the new pulls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .compare import Range, difference, more_pulls, score_range
from .config import Config
from .scoring import Score, score

if TYPE_CHECKING:
    from .lab import Stage

CURRENT = "current"  # The fingertip already on the gripper.
MANY_PULLS = 50

Who = int | str


@dataclass
class Check:
    number: int
    stage: Stage
    who: list[Who]
    sheets: list[range]  # Which repeats each result sheet asks for.
    pulls: dict[Who, dict[tuple[str, int], float]]

    @property
    def repeats(self) -> int:
        return self.sheets[-1].stop - 1

    def missing(self, who: Who, repeats: range) -> list[tuple[Who, str, int]]:
        return [
            (who, fabric, repeat)
            for fabric in self.stage.config.fabrics
            for repeat in repeats
            if (fabric, repeat) not in self.pulls[who]
        ]

    def usable(self, who: Who) -> dict[str, list[float]] | None:
        """Pulls by fabric from every completely filled sheet, or None without one.

        A half-filled sheet may hold only the easy fabrics or the lucky pulls.
        """
        repeats = [r for sheet in self.sheets if not self.missing(who, sheet) for r in sheet]
        if not repeats:
            return None
        return {f: [self.pulls[who][f, r] for r in repeats] for f in self.stage.config.fabrics}


@dataclass(frozen=True)
class Entrant:
    who: Who
    pulls: dict[str, list[float]]
    score: Score
    range: Range
    gap: Range | None  # Lead over the current fingertip.


@dataclass(frozen=True)
class Outcome:
    check: Check
    entrants: list[Entrant]  # Designs, best first.
    current: Entrant | None
    failed: list[int]

    @property
    def pick(self) -> Entrant:
        """The design to use: one that clearly beats the current fingertip, if any does."""
        clear = [e for e in self.entrants if e.gap is not None and e.gap.low > 0]
        return (clear or self.entrants)[0]

    @property
    def unclear(self) -> bool:
        gap = self.pick.gap
        return gap is not None and gap.low <= 0 <= gap.high

    @property
    def more(self) -> int | None:
        """Extra pulls per fabric worth doing to settle an unclear comparison."""
        if not self.unclear:
            return None
        pulls = min(len(next(iter(e.pulls.values()))) for e in (self.pick, self.current))
        extra = more_pulls(self.pick.gap, pulls)
        return extra if extra is not None and extra <= MANY_PULLS else None

    def verdict(self) -> str:
        pick, gap = self.pick, self.pick.gap
        mine = f"{pick.score.total:.2f}"
        if gap is None:
            return (
                f"Design {pick.who} did best in the new pulls: {mine}, "
                f"probably between {pick.range.low:.2f} and {pick.range.high:.2f}."
            )
        scores = f"{mine} against {self.current.score.total:.2f}"
        if self.unclear:
            advice = (
                f"If the gap stays the same, about {self.more} more pulls per fabric "
                "would settle it."
                if self.more
                else f"If it really is this small, even {MANY_PULLS} more pulls per fabric "
                "would not settle it."
            )
            return (
                f"No clear difference between design {pick.who} and your current fingertip: "
                f"{scores}. {advice}"
            )
        low, high = sorted((abs(gap.low), abs(gap.high)))
        between = f"The gap is probably between {low:.2f} and {high:.2f}."
        if gap.low > 0:
            return f"Design {pick.who} is better than your current fingertip: {scores}. {between}"
        return (
            f"Design {pick.who} did best of the checked designs but is worse than your "
            f"current fingertip: {scores}. {between}"
        )


def judge(check: Check, failed: list[int], config: Config) -> Outcome | None:
    """What the check shows so far, or None before any design is completely pulled."""
    target, weight = config.target_force, config.worst_fabric_weight
    pulls = {who: check.usable(who) for who in check.who if who not in failed}
    mine = pulls.pop(CURRENT, None)
    found = {who: forces for who, forces in pulls.items() if forces is not None}
    if not found:
        return None

    def entrant(who: Who, forces: dict[str, list[float]], compare: bool) -> Entrant:
        gap = difference(forces, mine, target, weight, len(pulls)) if compare else None
        return Entrant(
            who, forces, score(forces, target, weight), score_range(forces, target, weight), gap
        )

    entrants = [entrant(who, forces, mine is not None) for who, forces in found.items()]
    entrants.sort(key=lambda e: -e.score.total)
    current = entrant(CURRENT, mine, False) if mine is not None else None
    return Outcome(check, entrants, current, failed)
