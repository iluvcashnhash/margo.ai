"""One experiment on disk: proposes designs, collects results, keeps the history.

Folder layout:
    experiment.yaml       written by the user
    journal.jsonl         everything that happened; the only source of truth
    designs/0001/*.stl    models of each design
    plates/batch-001-1.stl  a whole batch laid out for the printer
    sheets/batch-001.csv  result sheets for manual tests
    sheets/check-001.csv  result sheets for checking the best designs again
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

from . import plates, shapes
from .check import CURRENT, Check, Outcome, Who, judge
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
    check: int | None = None  # The latest check the sheet belongs to.


@dataclass(frozen=True)
class _Row:
    line: int
    check: int | None
    who: Who
    fabric: str
    repeat: int
    force: float | None


class Lab:
    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.config = load_config(self.folder / EXPERIMENT)
        self.journal = Journal(self.folder / JOURNAL)
        self.stages: list[Stage] = []
        self.tested: dict[int, Tested] = {}
        self.batches = 0
        self.checks: list[Check] = []
        self._latest: Path | None = None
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
            self._latest = self.sheet(self.batches)
        elif event["type"] == "check_started":
            who = [*event["designs"], *([CURRENT] if event["current"] else [])]
            first = range(1, event["repeats"] + 1)
            self.checks.append(
                Check(event["check"], self.stages[-1], who, [first], {w: {} for w in who})
            )
            self._latest = self.check_sheet(self.checks[-1], 0)
        elif event["type"] == "check_extended":
            check = self.checks[event["check"] - 1]
            check.sheets.append(range(check.repeats + 1, event["repeats"] + 1))
            self._latest = self.check_sheet(check, len(check.sheets) - 1)
        elif event["type"] == "pulls_recorded":
            for pull in event["pulls"]:
                key = (pull["fabric"], pull["repeat"])
                self._pulls(pull.get("check"), pull["design"])[key] = pull["force"]
        elif event["type"] == "design_failed":
            self.tested[event["design"]].failed = event["reason"]
        elif event["type"] == "failure_withdrawn":
            self.tested[event["design"]].failed = None

    def _pulls(self, check: int | None, who: Who) -> dict[tuple[str, int], float]:
        return self.tested[who].pulls if check is None else self.checks[check - 1].pulls[who]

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

    # Checks

    def _valid_checks(self) -> list[Check]:
        """Checks made the way the current stage tests, newest first."""
        now = _conditions(self.active)
        return [c for c in reversed(self.checks) if _conditions(c.stage.config) == now]

    def _in_check(self, check: Check) -> list[Who]:
        return [w for w in check.who if w == CURRENT or self.tested[w].failed is None]

    def check_missing(self, check: Check, sheet: range | None = None) -> list[tuple[Who, str, int]]:
        """Pulls still to do, leaving out designs that broke."""
        repeats = sheet or range(1, check.repeats + 1)
        return [pull for who in self._in_check(check) for pull in check.missing(who, repeats)]

    def open_check(self) -> Check | None:
        """The latest check, if it still waits for results."""
        latest = next(iter(self._valid_checks()), None)
        if latest is None or not self._designs_left(latest) or not self.check_missing(latest):
            return None
        return latest

    def overtaken_check(self) -> Check | None:
        """The latest check, if a later stage changed the test before it was finished."""
        latest = self.checks[-1] if self.checks else None
        if latest is None or latest in self._valid_checks() or not self.check_missing(latest):
            return None
        return latest

    def _designs_left(self, check: Check) -> bool:
        return any(who != CURRENT for who in self._in_check(check))

    def outcome(self) -> Outcome | None:
        """The latest check that was finished, or else whatever the others show so far."""
        found = []
        for check in self._valid_checks():
            failed = [w for w in check.who if w not in self._in_check(check)]
            outcome = judge(check, failed, self.active)
            if outcome and outcome.finished:
                return outcome
            found += [outcome] if outcome else []
        return found[0] if found else None

    def confirm(
        self, top: int = 3, repeats: int = 5, current: bool = True, new: bool = False
    ) -> tuple[Path | None, bool]:
        """Start a check of the best designs, or return the sheet of an unfinished one.

        In the simulator the pulls are made at once and there is no sheet.
        """
        self._require_current_file()
        check = None if new else self.open_check()
        started = check is None
        if check is None:
            best = [result.id for result in self.ranking() if result.failed is None][:top]
            if not best:
                raise LabError("there are no results to check under the current test conditions")
            self._refuse_leftover(self._check_path(len(self.checks) + 1, 0), "check")
            self._write(
                "human",
                "check_started",
                check=len(self.checks) + 1,
                designs=best,
                current=current and self.active.tester == "manual",
                repeats=repeats,
            )
            check = self.checks[-1]
        return self._continue_check(check), started

    def extend(self, more: int) -> Path | None:
        """Ask for more pulls in the latest check."""
        self._require_current_file()
        check = next(iter(self._valid_checks()), None)
        if check is None:
            raise LabError("there is no check under the current test conditions to extend")
        if self.check_missing(check):
            raise LabError(f"check {check.number} is unfinished; record its results first")
        if not self._designs_left(check):
            raise LabError(f"every design in check {check.number} has failed; start a new one")
        self._refuse_leftover(self._check_path(check.number, len(check.sheets)), "check")
        self._write("human", "check_extended", check=check.number, repeats=check.repeats + more)
        return self._continue_check(check)

    def _continue_check(self, check: Check) -> Path | None:
        if self.active.tester == "simulator":
            config = check.stage.config
            pulls = []
            for who, fabric, repeat in self.check_missing(check):
                index = list(config.fabrics).index(fabric)
                # One number more than in the search, so these pulls are new.
                rng = np.random.default_rng([config.seed, who, index, repeat, check.number])
                force = simulate_pull(config, self.tested[who].design, fabric, rng)
                pulls.append({**_pull(who, fabric, repeat, force), "check": check.number})
            self._write("program", "pulls_recorded", source="simulator", pulls=pulls)
            return None
        part = next(i for i, sheet in enumerate(check.sheets) if self.check_missing(check, sheet))
        path = self.check_sheet(check, part)
        self._complete_sheet(
            path,
            ("check", *COLUMNS),
            [
                [check.number, who, f, r, check.pulls[who].get((f, r), "")]
                for who in self._in_check(check)
                for f in check.stage.config.fabrics
                for r in check.sheets[part]
            ],
        )
        return path

    def check_sheet(self, check: Check, part: int) -> Path:
        return self._check_path(check.number, part)

    def _check_path(self, number: int, part: int) -> Path:
        suffix = f"-{part + 1}" if part else ""
        return self.folder / "sheets" / f"check-{number:03d}{suffix}.csv"

    def _refuse_leftover(self, path: Path, owner: str) -> None:
        if path.exists() and self.active.tester == "manual":
            raise LabError(
                f"{path} already exists but belongs to no {owner} in the journal. "
                "Move it away so that old results are not taken for new ones"
            )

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
            self._refuse_leftover(self.sheet(self.batches + 1), "batch")
            self._propose(self.config.batch_size)
        batch = self.pending()[0].batch
        unprinted = self.unprinted()
        if not new and unprinted:
            # A design may have failed, the plate size may have changed, or the batch may
            # come from version 0.1, which did not engrave numbers.
            models = {t.id: _models(t) for t in unprinted}
            self._write_plates(batch, models)
            self._write_models(models)
        path = self.sheet(batch)
        self._complete_sheet(
            path,
            COLUMNS,
            [
                [t.id, fabric, repeat, t.pulls.get((fabric, repeat), "")]
                for t in self.tested.values()
                if t.batch == batch and t.failed is None
                for fabric, repeat in t.expected
            ],
        )
        return path, new

    def unprinted(self) -> list[Tested]:
        """Designs of the current batch that nobody has pulled yet."""
        return [t for t in self.pending() if not t.pulls]

    def record(self, sheet: Path) -> RecordResult:
        """Import a filled sheet. Either every filled row is accepted or none is."""
        if not any(stage.config.tester == "manual" for stage in self.stages):
            if self.active.tester == "simulator":
                raise LabError("this experiment uses the simulator, so there is nothing to record")
            raise LabError("no designs were suggested yet; start with 'margo suggest'")
        rows = _read_sheet(Path(sheet))
        seen: set[tuple] = set()
        pulls, added, corrected, unchanged, cleared = [], 0, 0, 0, 0
        for row in rows:
            if row.force is None:
                cleared += self._recorded(row) is not None
                continue
            self._require_expected(row)
            key = (row.check, row.who, row.fabric, row.repeat)
            if key in seen:
                raise LabError(f"line {row.line}: this pull is listed twice")
            seen.add(key)
            before = self._recorded(row)
            if before == row.force:
                unchanged += 1
                continue
            added += before is None
            corrected += before is not None
            pull = _pull(row.who, row.fabric, row.repeat, row.force)
            pulls.append(pull if row.check is None else {**pull, "check": row.check})
        if pulls:
            self._write("human", "pulls_recorded", source=Path(sheet).name, pulls=pulls)
        batches = {self.tested[who].batch for check, who, _, _ in seen if check is None}
        missing = sum(t.missing for t in self.tested.values() if t.batch in batches)
        checks = sorted({check for check, *_ in seen if check is not None})
        missing += sum(len(self.check_missing(self.checks[number - 1])) for number in checks)
        last = checks[-1] if checks else None
        return RecordResult(added, corrected, unchanged, cleared, missing, last)

    def _recorded(self, row: _Row) -> float | None:
        try:
            return self._pulls(row.check, row.who).get((row.fabric, row.repeat))
        except (KeyError, IndexError):
            return None

    def _require_expected(self, row: _Row) -> None:
        """Refuse a result nobody asked for."""
        where = f"line {row.line}"
        if row.check is None:
            tested = self.tested.get(row.who)
            if tested is None or tested.stage.config.tester != "manual":
                raise LabError(f"{where}: design {row.who} was never suggested")
            config, repeats = tested.stage.config, tested.stage.config.repeats
        else:
            check = self.checks[row.check - 1] if 1 <= row.check <= len(self.checks) else None
            if check is None or check.stage.config.tester != "manual":
                raise LabError(f"{where}: check {row.check} was never started")
            if row.who not in check.who:
                name = "the current fingertip" if row.who == CURRENT else f"design {row.who}"
                raise LabError(f"{where}: {name} is not part of check {row.check}")
            config, repeats = check.stage.config, check.repeats
        if row.fabric not in config.fabrics:
            known = ", ".join(config.fabrics)
            raise LabError(f"{where}: unknown fabric {row.fabric!r} (expected {known})")
        if not 1 <= row.repeat <= repeats:
            raise LabError(f"{where}: repeat must be from 1 to {repeats}")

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
        first = max(self.tested, default=0) + 1
        batch = [
            Tested(number, self.batches + 1, self.stages[-1], design)
            for number, design in enumerate(designs, start=first)
        ]
        models = {t.id: _models(t) for t in batch}
        if config.tester == "manual":
            self._write_plates(self.batches + 1, models)
        self._write_models(models)
        entries = [{"id": t.id, "parameters": t.design} for t in batch]
        # Written last and as one line: a crash leaves either the whole batch or none.
        self._write("program", "batch_proposed", batch=self.batches + 1, designs=entries)

    def _write_models(self, models: Models) -> None:
        for number, pair in models.items():
            folder = self.folder / "designs" / f"{number:04d}"
            folder.mkdir(parents=True, exist_ok=True)
            for finger, mesh in pair.items():
                shapes.write_stl(mesh, folder / f"{finger}.stl")

    def _write_plates(self, batch: int, models: Models) -> None:
        meshes = [mesh for pair in models.values() for mesh in pair.values()]
        try:
            # The file, not the stage: a new plate size needs no new stage.
            found = plates.arrange(meshes, self.config.plate)
        except ValueError as error:
            raise LabError(f"{error}. Set the size of your plate in {EXPERIMENT}") from None
        folder = self.folder / "plates"
        folder.mkdir(exist_ok=True)
        for path in self.plates(batch)[len(found) :]:
            path.unlink()
        for index, mesh in enumerate(found):
            shapes.write_stl(mesh, self._plate(batch, index))

    def _plate(self, batch: int, index: int) -> Path:
        return self.folder / "plates" / f"batch-{batch:03d}-{index + 1}.stl"

    def plates(self, batch: int) -> list[Path]:
        """Models of a whole batch, one file per printer plate."""
        found: list[Path] = []
        while (path := self._plate(batch, len(found))).exists():
            found.append(path)
        return found

    def latest_sheet(self) -> Path:
        return self._latest or self.sheet(self.batches)

    def sheet(self, batch: int) -> Path:
        return self.folder / "sheets" / f"batch-{batch:03d}.csv"

    def _complete_sheet(self, path: Path, columns: tuple[str, ...], rows: list[list]) -> None:
        """Write a sheet, or add the rows it lacks. What the user typed is never touched."""
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            delimiter = ";" if _decimal_comma() else ","
            # The byte order mark makes Excel read non-English fabric names correctly.
            path.write_text(_csv([columns, *rows], delimiter), encoding="utf-8-sig", newline="")
            return
        try:
            present = {(row.who, row.fabric, row.repeat) for row in _read_sheet(path)}
        except LabError:
            return  # Half-typed; 'record' explains what is wrong with it.
        # Rows go missing when a design is marked as failed and then taken back.
        absent = [row for row in rows if row[-1] == "" and tuple(row[-4:-1]) not in present]
        if absent:
            text = path.read_bytes().decode("utf-8-sig")
            header = next(csv.reader([text.partition("\n")[0]], delimiter=_delimiter(text)))
            order = [columns.index(name) if name in columns else None for name in header]
            cells = [["" if i is None else row[i] for i in order] for row in absent]
            with path.open("a", encoding="utf-8", newline="") as file:
                file.write("" if text.endswith("\n") else "\r\n")
                file.write(_csv(cells, _delimiter(text)))


Models = dict[int, dict[str, shapes.Mesh]]


def _models(tested: Tested) -> dict[str, shapes.Mesh]:
    config = tested.stage.config
    return shapes.build(config.template, tested.design, config.mount, tested.id)


def _conditions(config: Config) -> tuple:
    """Results are comparable only if these are equal."""
    return config.tester, config.grip_force, config.target_force, config.fabrics


def _pull(design: Who, fabric: str, repeat: int, force: float) -> dict:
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


def _csv(rows: list, delimiter: str) -> str:
    text = io.StringIO(newline="")
    csv.writer(text, delimiter=delimiter).writerows(rows)
    return text.getvalue()


def _delimiter(text: str) -> str:
    return max(",;\t", key=text.partition("\n")[0].count)


def _read_sheet(path: Path) -> list[_Row]:
    """Rows of a result sheet. Broken rows without a force are left out."""
    try:
        text = path.read_bytes().decode("utf-8-sig")
    except FileNotFoundError:
        raise LabError(f"{path} not found") from None
    except UnicodeDecodeError:
        raise LabError(f"{path} is not UTF-8; save it as 'CSV UTF-8'") from None
    header = text.partition("\n")[0]
    reader = csv.DictReader(io.StringIO(text, newline=""), delimiter=_delimiter(text))
    absent = [name for name in COLUMNS if name not in (reader.fieldnames or [])]
    if absent and all(name in header for name in COLUMNS):
        raise LabError(
            f"{path.name} was saved with everything in one column. In your spreadsheet use "
            "Data > From Text/CSV with a comma as the separator, or edit it as plain text"
        )
    if absent:
        raise LabError(f"{path.name} lacks the column {', '.join(absent)}")
    is_check = "check" in reader.fieldnames
    if not is_check and path.name.startswith("check-"):
        raise LabError(f"{path.name} lacks the column check")
    rows = []
    for row in reader:
        line = reader.line_num
        written = (row["held_force_n"] or "").strip()
        extra = [cell for cell in row.get(None, []) if cell.strip()]
        if extra:
            raise LabError(
                f"line {line}: too many columns. If {written},{extra[0]} is one number, "
                f"write it as {written}.{extra[0]}"
            )
        force = None
        if written:
            try:
                force = float(written.replace(",", "."))
            except ValueError:
                force = math.nan
            if not math.isfinite(force) or force < 0:
                raise LabError(
                    f"line {line}: held_force_n must be a force in newtons, not {written!r}"
                )
        try:
            check = int(row["check"] or "") if is_check else None
            name = (row["design"] or "").strip()
            who = CURRENT if is_check and name.lower() == CURRENT else int(name)
            repeat = int(row["repeat"] or "")
        except ValueError:
            if force is None:
                continue
            columns = "check, design and repeat" if is_check else "design and repeat"
            raise LabError(f"line {line}: {columns} must be whole numbers") from None
        rows.append(_Row(line, check, who, (row["fabric"] or "").strip(), repeat, force))
    return rows
