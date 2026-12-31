"""Append-only record of everything that happened in an experiment.

One JSON object per line. The journal is the only source of truth: progress is
rebuilt by reading it, so stopping the program at any moment is safe.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal


class JournalError(RuntimeError):
    """The journal is damaged and must not be guessed at."""


class Journal:
    def __init__(self, path: Path):
        self.path = Path(path)

    def read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        lines = self.path.read_bytes().split(b"\n")
        events = []
        for number, line in enumerate(lines, start=1):
            event = _parse(line)
            if event is not None:
                events.append(event)
            elif line and number < len(lines):
                raise JournalError(
                    f"{self.path} is damaged at line {number}. "
                    "Restore the file from a backup or remove that line."
                )
        return events

    def append(self, actor: Literal["human", "program"], type: str, **data: Any) -> dict[str, Any]:
        now = datetime.now(UTC).isoformat(timespec="milliseconds")
        event = {"time": now, "actor": actor, "type": type, **data}
        line = json.dumps(event, ensure_ascii=False, allow_nan=False).encode() + b"\n"
        self._repair_end()
        with self.path.open("ab") as file:
            file.write(line)
            file.flush()
            os.fsync(file.fileno())
        return event

    def _repair_end(self) -> None:
        """Finish or drop a last line that a crash cut short."""
        if not self.path.exists():
            return
        data = self.path.read_bytes()
        kept, _, tail = data.rpartition(b"\n")
        if not tail:
            return
        with self.path.open("r+b") as file:
            if _parse(tail) is None:
                file.truncate(len(data) - len(tail))
            else:
                file.seek(0, os.SEEK_END)
                file.write(b"\n")


def _parse(line: bytes) -> dict[str, Any] | None:
    try:
        event = json.loads(line)
    except ValueError:  # Covers broken UTF-8 as well as broken JSON.
        return None
    return event if isinstance(event, dict) and {"actor", "type"} <= event.keys() else None
