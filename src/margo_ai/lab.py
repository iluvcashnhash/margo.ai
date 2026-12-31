"""One experiment on disk: proposes designs, collects results, keeps the history.

Folder layout:
    experiment.yaml       written by the user
    journal.jsonl         everything that happened; the only source of truth
    designs/0001/*.stl    models of each design
    sheets/batch-001.csv  result sheets for manual tests
"""

from __future__ import annotations

import csv
import io
import locale
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import shapes
from .config import Config, ConfigError, load_config
from .journal import Journal, JournalError
from .optimizer import Design, propose
from .scoring import Score, score
from .simulator import simulate_pull

EXPERIMENT, JOURNAL = "experiment.yaml", "journal.jsonl"
COLUMNS = ("design", "fabric", "repeat", "held_force_n")


class LabError(RuntimeError):
    """The request does not fit the state of the experiment."""


@dataclass(frozen=True)
class Stage:
    number: int
    config: Config
    note: str
    time: str


@dataclass
class Tested:
    """A proposed design and what is known about it."""

    id: int
    batch: int
    stage: Stage
    design: Design
    pulls: dict[tuple[str, int], float] = field(default_factory=dict)
    failed: str | None = None

    @property
    def expected(self) -> list[tuple[str, int]]:
        config = self.stage.config
        return [(f, r) for f in config.fabrics for r in range(1, config.repeats + 1)]

    @property
    def missing(self) -> int:
        return 0 if self.failed is not None else len(self.expected) - len(self.pulls)

    def by_fabric(self) -> dict[str, list[float]]:
        if self.failed is not None:
            return {fabric: [0.0] for fabric in self.stage.config.fabrics}
        found: dict[str, list[float]] = {fabric: [] for fabric in self.stage.config.fabrics}
        for fabric, repeat in self.expected:
            if (fabric, repeat) in self.pulls:
                found[fabric].append(self.pulls[fabric, repeat])
        return found


@dataclass(frozen=True)
class Result:
    id: int
    stage: int
    template: str
    design: Design
    score: Score
    pulls: dict[str, list[float]]
    failed: str | None


@dataclass(frozen=True)
class RecordResult:
    added: int
    corrected: int
    unchanged: int
    cleared: int  # Empty cells whose recorded value was kept.
    missing: int


class Lab:
    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.config = load_config(self.folder / EXPERIMENT)
        self.journal = Journal(self.folder / JOURNAL)
        self.stages: list[Stage] = []
        self.tested: dict[int, Tested] = {}
        self.batches = 0
        for event in self.journal.read():
            try:
                self._apply(event)
            except (KeyError, IndexError, TypeError, ConfigError) as error:
                raise JournalError(
                    f"{self.journal.path} does not add up, probably because a line is missing "
                    f"({event['type']}: {error}). Restore the file from a backup."
                ) from None

    # What is known

    def _apply(self, event: dict) -> None:
        if event["type"] == "stage_started":
            config = Config.from_dict(event["config"])
            number = len(self.stages) + 1
            self.stages.append(Stage(number, config, event["note"], event["time"]))
        elif event["type"] == "batch_proposed":
            self.batches = event["batch"]
            for entry in event["designs"]:
                self.tested[entry["id"]] = Tested(
                    entry["id"], event["batch"], self.stages[-1], entry["parameters"]
                )
        elif event["type"] == "pulls_recorded":
            for pull in event["pulls"]:
                key = (pull["fabric"], pull["repeat"])
                self.tested[pull["design"]].pulls[key] = pull["force"]
        elif event["type"] == "design_failed":
            self.tested[event["design"]].failed = event["reason"]
        elif event["type"] == "failure_withdrawn":
            self.tested[event["design"]].failed = None

    @property
    def active(self) -> Config:
        """Settings of the current stage, or of the file before the first one."""
        return self.stages[-1].config if self.stages else self.config

    @property
    def edited(self) -> bool:
        """Whether the file differs from what the current stage was started with."""
        return bool(self.stages) and self.config != self.stages[-1].config

    def pending(self) -> list[Tested]:
        return [t for t in self.tested.values() if t.missing and t.stage is self.stages[-1]]

    def left_behind(self) -> list[Tested]:
        """Designs of earlier stages that were handed out for manual tests and never finished."""
        return [
            t
            for t in self.tested.values()
            if t.missing and t.stage is not self.stages[-1] and t.stage.config.tester == "manual"
        ]

    def _comparable(self) -> list[Tested]:
        """Finished designs tested the way the current stage tests them."""
        now = _conditions(self.active)
        return [
            t for t in self.tested.values() if not t.missing and _conditions(t.stage.config) == now
        ]

    def ranking(self) -> list[Result]:
        results = [
            Result(
                id=t.id,
                stage=t.stage.number,
                template=t.stage.config.template,
                design=t.design,
                score=self._score(t),
                pulls=t.by_fabric(),
                failed=t.failed,
            )
            for t in self._comparable()
        ]
        return sorted(results, key=lambda r: (r.failed is not None, -r.score.total, r.id))

    def learned(self) -> list[tuple[Design, float]]:
        """Earlier results the optimizer may use for the current shape."""
        return [
            (t.design, self._score(t).total) for t in self._comparable() if self._same_search(t)
        ]

    def _same_search(self, tested: Tested) -> bool:
        config = self.active
        return tested.stage.config.template == config.template and all(
            tested.design[name] == value for name, value in config.fixed.items()
        )

    def _score(self, tested: Tested) -> Score:
        config = self.active
        return score(tested.by_fabric(), config.target_force, config.worst_fabric_weight)

    # Actions

    def run(self, total: int, progress: Callable[[Tested, Score], None] | None = None) -> None:
        """Test in the simulator until the experiment holds `total` designs."""
        self._require_tester("simulator", "use 'margo suggest' and 'margo record'")
        self._require_current_file()
        while True:
            for tested in self.pending():
                config = tested.stage.config
                pulls = []
                for fabric, repeat in tested.expected:
                    index = list(config.fabrics).index(fabric)
                    rng = np.random.default_rng([config.seed, tested.id, index, repeat])
                    force = simulate_pull(config, tested.design, fabric, rng)
                    pulls.append(_pull(tested.id, fabric, repeat, force))
                self._write("program", "pulls_recorded", source="simulator", pulls=pulls)
                if progress:
                    done = self.tested[tested.id]
                    progress(done, self._score(done))
            remaining = total - len(self.tested)
            if remaining <= 0:
                return
            self._propose(remaining)

    def suggest(self) -> tuple[Path, bool]:
        """Return the sheet to fill and whether it belongs to a new batch."""
        self._require_tester("manual", "use 'margo run'")
        self._require_current_file()
        new = not (self.stages and self.pending())
        if new:
            stale = self.sheet(self.batches + 1)
            if stale.exists():
                raise LabError(
                    f"{stale} already exists but belongs to no batch in the journal. "
                    "Move it away so that old results are not taken for new ones"
                )
            self._propose(self.config.batch_size)
        batch = self.pending()[0].batch
        path = self.sheet(batch)
        if not path.exists():
            self._write_sheet(path, [t for t in self.tested.values() if t.batch == batch])
        return path, new

    def record(self, sheet: Path) -> RecordResult:
        """Import a filled sheet. Either every filled row is accepted or none is."""
        if not any(stage.config.tester == "manual" for stage in self.stages):
            if self.active.tester == "simulator":
                raise LabError("this experiment uses the simulator, so there is nothing to record")
            raise LabError("no designs were suggested yet; start with 'margo suggest'")
        entries, empty = _read_sheet(Path(sheet))
        seen: set[tuple[int, str, int]] = set()
        pulls, added, corrected, unchanged = [], 0, 0, 0
        for line, number, fabric, repeat, force in entries:
            tested = self.tested.get(number)
            if tested is None or tested.stage.config.tester != "manual":
                raise LabError(f"line {line}: design {number} was never suggested")
            config = tested.stage.config
            if fabric not in config.fabrics:
                known = ", ".join(config.fabrics)
                raise LabError(f"line {line}: unknown fabric {fabric!r} (expected {known})")
            if not 1 <= repeat <= config.repeats:
                raise LabError(f"line {line}: repeat must be from 1 to {config.repeats}")
            if (number, fabric, repeat) in seen:
                raise LabError(f"line {line}: this pull is listed twice")
            seen.add((number, fabric, repeat))
            before = tested.pulls.get((fabric, repeat))
            if before == force:
                unchanged += 1
                continue
            added += before is None
            corrected += before is not None
            pulls.append(_pull(number, fabric, repeat, force))
        if pulls:
            self._write("human", "pulls_recorded", source=Path(sheet).name, pulls=pulls)
        batches = {self.tested[number].batch for number, _, _ in seen}
        missing = sum(t.missing for t in self.tested.values() if t.batch in batches)
        cleared = sum(
            (fabric, repeat) in self.tested[number].pulls
            for number, fabric, repeat in empty
            if number in self.tested
        )
        return RecordResult(added, corrected, unchanged, cleared, missing)

    def fail(self, number: int, reason: str) -> None:
        """Mark a design that could not be printed or tested. It scores zero."""
        tested = self.tested.get(number)
        if tested is None:
            raise LabError(f"there is no design {number}")
        if tested.stage.config.tester != "manual":
            raise LabError("designs can fail only in manual tests, not in the simulator")
        if tested.failed is not None:
            raise LabError(f"design {number} is already marked as failed: {tested.failed}")
        if not reason.strip():
            raise LabError("say why the design failed")
        self._write("human", "design_failed", design=number, reason=reason.strip())

    def unfail(self, number: int) -> None:
        """Take back `fail`. Pulls recorded for the design count again."""
        tested = self.tested.get(number)
        if tested is None or tested.failed is None:
            raise LabError(f"design {number} is not marked as failed")
        self._write("human", "failure_withdrawn", design=number)

    def revise(self, note: str) -> None:
        """Start a new stage with the edited experiment file."""
        if not self.stages:
            raise LabError("the experiment has not started yet; just edit the file")
        if not self.edited:
            raise LabError(f"{EXPERIMENT} has not changed since stage {len(self.stages)} started")
        if not note.strip():
            raise LabError("say why you changed the experiment")
        self._start_stage(note.strip())

    # Internals

    def _write(self, actor, type: str, **data) -> None:
        self._apply(self.journal.append(actor, type, **data))

    def _start_stage(self, note: str) -> None:
        self._write("human", "stage_started", note=note, config=self.config.to_dict())

    def _require_tester(self, tester: str, advice: str) -> None:
        if self.config.tester != tester:
            used = "the simulator" if self.config.tester == "simulator" else "manual tests"
            raise LabError(f"this experiment uses {used}; {advice}")

    def _require_current_file(self) -> None:
        if self.edited:
            raise LabError(
                f"{EXPERIMENT} was edited after stage {len(self.stages)} started. "
                "Run 'margo revise' with a reason to continue with the new settings"
            )

    def _propose(self, limit: int) -> None:
        if not self.stages:
            self._start_stage("")
        config = self.active
        rng = np.random.default_rng([config.seed, len(self.tested)])
        count = min(limit, config.batch_size)
        waiting = [
            t.design
            for t in self.left_behind()
            if self._same_search(t) and _conditions(t.stage.config) == _conditions(config)
        ]
        designs = propose(config, self.learned(), waiting, count, rng)
        entries = []
        for number, design in enumerate(designs, start=max(self.tested, default=0) + 1):
            folder = self.folder / "designs" / f"{number:04d}"
            folder.mkdir(parents=True, exist_ok=True)
            for finger, mesh in shapes.build(config.template, design, config.mount).items():
                shapes.write_stl(mesh, folder / f"{finger}.stl")
            entries.append({"id": number, "parameters": design})
        # Written last and as one line: a crash leaves either the whole batch or none.
        self._write("program", "batch_proposed", batch=self.batches + 1, designs=entries)

    def latest_sheet(self) -> Path:
        return self.sheet(self.batches)

    def sheet(self, batch: int) -> Path:
        return self.folder / "sheets" / f"batch-{batch:03d}.csv"

    def _write_sheet(self, path: Path, batch: list[Tested]) -> None:
        path.parent.mkdir(exist_ok=True)
        # The byte order mark makes Excel read non-English fabric names correctly.
        with path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file, delimiter=";" if _decimal_comma() else ",")
            writer.writerow(COLUMNS)
            for tested in batch:
                for fabric, repeat in tested.expected if tested.failed is None else []:
                    writer.writerow(
                        [tested.id, fabric, repeat, tested.pulls.get((fabric, repeat), "")]
                    )


def _conditions(config: Config) -> tuple:
    """Results are comparable only if these are equal."""
    return config.tester, config.grip_force, config.target_force, config.fabrics


def _pull(design: int, fabric: str, repeat: int, force: float) -> dict:
    return {"design": design, "fabric": fabric, "repeat": repeat, "force": force}


def _decimal_comma() -> bool:
    """Whether spreadsheets here write 48,5 and therefore separate columns with semicolons."""
    before = locale.setlocale(locale.LC_NUMERIC)
    try:
        locale.setlocale(locale.LC_NUMERIC, "")
        return locale.localeconv()["decimal_point"] == ","
    except locale.Error:
        return False
    finally:
        locale.setlocale(locale.LC_NUMERIC, before)


def _read_sheet(
    path: Path,
) -> tuple[list[tuple[int, int, str, int, float]], list[tuple[int, str, int]]]:
    """Rows with a force, as (line, design, fabric, repeat, force), and rows without one."""
    try:
        text = path.read_bytes().decode("utf-8-sig")
    except FileNotFoundError:
        raise LabError(f"{path} not found") from None
    except UnicodeDecodeError:
        raise LabError(f"{path} is not UTF-8; save it as 'CSV UTF-8'") from None
    header = text.partition("\n")[0]
    delimiter = max(",;\t", key=header.count)
    reader = csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter)
    absent = [name for name in COLUMNS if name not in (reader.fieldnames or [])]
    if absent and all(name in header for name in COLUMNS):
        raise LabError(
            f"{path.name} was saved with everything in one column. In your spreadsheet use "
            "Data > From Text/CSV with a comma as the separator, or edit it as plain text"
        )
    if absent:
        raise LabError(f"{path.name} lacks the column {', '.join(absent)}")
    entries, empty = [], []
    for row in reader:
        line = reader.line_num
        written = (row["held_force_n"] or "").strip()
        extra = [cell for cell in row.get(None, []) if cell.strip()]
        if extra:
            raise LabError(
                f"line {line}: too many columns. If {written},{extra[0]} is one number, "
                f"write it as {written}.{extra[0]}"
            )
        if not written:
            if (row["design"] or "").isdigit() and (row["repeat"] or "").isdigit():
                fabric = (row["fabric"] or "").strip()
                empty.append((int(row["design"]), fabric, int(row["repeat"])))
            continue
        try:
            force = float(written.replace(",", "."))
        except ValueError:
            force = math.nan
        if not math.isfinite(force) or force < 0:
            raise LabError(f"line {line}: held_force_n must be a force in newtons, not {written!r}")
        try:
            design, repeat = int(row["design"] or ""), int(row["repeat"] or "")
        except ValueError:
            raise LabError(f"line {line}: design and repeat must be whole numbers") from None
        entries.append((line, design, (row["fabric"] or "").strip(), repeat, force))
    return entries, empty
