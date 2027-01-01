"""A self-contained HTML report: the leader, each fabric, progress and history."""

from __future__ import annotations

from dataclasses import replace
from html import escape
from itertools import groupby
from typing import Any

import numpy as np

from . import shapes
from .check import Entrant, Outcome
from .config import Config
from .lab import Lab, LabError, Result

SIMULATED = (
    "These numbers come from a simplified, uncalibrated simulator. They are not real "
    "measurements and say nothing about how a printed fingertip will hold fabric."
)
TOP = 5


def render(lab: Lab) -> str:
    ranking = lab.ranking()
    if not ranking:
        raise LabError("there are no results under the current test conditions yet")
    config, best, outcome = lab.active, ranking[0], lab.outcome()
    warning = f'<p class="warning"><b>⚠ Simulation.</b> {escape(SIMULATED)}</p>'
    sections = [
        f"<header><h1>{escape(config.name)}</h1><p>{_summary(lab, ranking)}</p></header>",
        warning if config.tester == "simulator" else "",
        _checked(ranking, outcome) if outcome else "",
        _leader(lab, ranking, outcome if outcome and outcome.finished else None)
        if best.failed is None
        else "<section><h2>No design has worked yet</h2>"
        "<p>Every design tested so far was marked as failed.</p></section>",
        f"""<section><h2>Progress</h2>{_progress_chart(ranking)}
        <details><summary>All designs as a table</summary>{_ranking_table(ranking)}</details>
        </section>""",
        f"<section><h2>Top {min(TOP, len(ranking))}{' in the search' if outcome else ''}</h2>"
        f"{_ranking_table(ranking[:TOP])}</section>"
        if best.failed is None
        else "",
        f"<section><h2>Who decided what</h2>{_history(lab)}</section>",
    ]
    return _PAGE.format(title=escape(config.name), style=_STYLE, body="\n".join(sections), js=_JS)


def _checked(ranking: list[Result], outcome: Outcome) -> str:
    searched = {result.id: result.score.total for result in ranking}
    notes = []
    if outcome.failed:
        broken = ", ".join(str(number) for number in outcome.failed)
        notes.append(f"Left out because they failed: {broken}.")
    best = ranking[0]
    if best.id not in outcome.check.who and best.score.total > searched[outcome.pick.who]:
        notes.append(
            f"Design {best.id} has scored higher in the search and is not checked yet. "
            "To check it, run margo confirm."
        )
    rows = "".join(
        _checked_row(str(e.who), e, f"{searched[e.who]:.2f}", outcome) for e in outcome.entrants
    )
    if outcome.current:
        rows += _checked_row("current fingertip", outcome.current, "–", outcome)
    return f"""<section><h2>Checked with new pulls</h2><p>{escape(outcome.verdict())}</p>
        <div class="scroll"><table><thead><tr><th>Design</th><td>Score</td><td>Probably between</td>
        <td>Pulls per fabric</td><td>In the search</td><td>Against current</td></tr></thead>
        {rows}</table></div>
        <p class="note">Only pulls made after the designs were picked count here. Scores in the
        search tend to be higher, because a lucky pull helps a design to be picked.
        {escape(" ".join(notes))}</p></section>"""


def _checked_row(name: str, entrant: Entrant, searched: str, outcome: Outcome) -> str:
    gap = entrant.gap
    if gap is None:
        state = "–"
    elif gap.low > 0:
        state = f"▲ better by {gap.value:.2f}"
    elif gap.high < 0:
        state = f"▼ worse by {-gap.value:.2f}"
    else:
        state = "no clear difference"
    pulls = len(next(iter(entrant.pulls.values())))
    return (
        f"<tr><th>{escape(name)}</th><td>{entrant.score.total:.2f}</td>"
        f"<td>{entrant.range.low:.2f} to {entrant.range.high:.2f}</td><td>{pulls}</td>"
        f"<td>{searched}</td><td>{state}</td></tr>"
    )


def _leader(lab: Lab, ranking: list[Result], outcome: Outcome | None) -> str:
    config, best = lab.active, ranking[0]
    if outcome:
        pick = outcome.pick
        best = next(result for result in ranking if result.id == pick.who)
        best = replace(best, score=pick.score, pulls=pick.pulls)
    pulls = len(next(iter(best.pulls.values())))
    holes = ""
    if lab.stages[best.stage - 1].config.mount != config.mount:
        holes = (
            f"<p class='note'>These models have the earlier screw holes, from stage {best.stage}. "
            "Check that they fit before you print them again.</p>"
        )
    caution = (
        ""
        if outcome
        else f"""<p class="note">This design won out of {len(ranking)}, judged by
        {_count(pulls, "pull")} per fabric. Winners picked this way tend to look a
        little better than they are, so repeat the test before relying on it: run
        margo confirm.</p>"""
    )
    title = "Best of the checked designs" if outcome else "Best design so far"
    return f"""<section><h2>{title}: {best.id}</h2>
        <p>Score {best.score.total:.2f} out of 1. Weakest fabric:
        <b>{escape(best.score.worst_fabric)}</b>.
        Models: <code>designs/{best.id:04d}/</code></p>{holes}
        <div class="pair"><figure>{_profile(best)}
        <figcaption>Both fingertips from the side, slightly apart. Screw holes are not
        drawn</figcaption></figure>{_parameters(best)}</div>{caution}</section>
        <section><h2>How design {best.id} holds each fabric</h2>
        <p class="note">1 means that every pull reached {config.target_force:g} N. Force above
        that does not make up for a weaker pull.</p>
        {_fabric_chart(config, best)}{_fabric_table(config, best)}</section>"""


def _summary(lab: Lab, ranking: list[Result]) -> str:
    tester = "simulated" if lab.active.tester == "simulator" else "tested by hand"
    text = f"{_count(len(ranking), 'design')} {tester} in {_count(len(lab.stages), 'stage')}."
    others = len(lab.tested) - len(ranking)
    if others:
        text += f" {others} more are unfinished or were tested under other conditions."
    return text


def _count(number: int, noun: str, plural: str = "s") -> str:
    return f"{number} {noun}{'' if number == 1 else plural}"


def _parameters(result: Result) -> str:
    rows = "".join(
        f"<tr><th>{escape(name)}</th><td>{value:g} mm</td></tr>"
        for name, value in result.design.items()
    )
    return f"<table><tr><th>shape</th><td>{escape(result.template)}</td></tr>{rows}</table>"


def _profile(result: Result) -> str:
    design = result.design
    half, gap = design["length"] / 2, 2.0
    x = np.linspace(-half, half, 601)
    a = shapes.surface(result.template, design, x, "finger_a")
    b = shapes.surface(result.template, design, x, "finger_b")
    height = 2 * design["base"] + 2 * design["depth"] + gap
    if result.template == "waves":
        height -= design["depth"]  # The waves reach into each other.

    def outline(edge: np.ndarray, back: float) -> str:
        points = [(-half, back), *zip(x, edge), (half, back)]
        return " ".join(f"{px + half:.2f},{py:.2f}" for px, py in points)

    return (
        f'<svg class="profile" viewBox="-0.5 -0.5 {2 * half + 1:.2f} {height + 1:.2f}" role="img" '
        f'aria-label="Side profile of the fingertip pair">'
        f'<polygon points="{outline(b, 0)}"/>'
        f'<polygon points="{outline(height - a, height)}"/></svg>'
    )


def _held(config: Config, forces: list[float]) -> int:
    return sum(force >= config.target_force for force in forces)


def _fabric_chart(config: Config, best: Result) -> str:
    row, left, width = 34, 170, 520
    parts = []
    for index, (fabric, value) in enumerate(best.score.per_fabric.items()):
        y, forces = index * row + 8, best.pulls[fabric]
        length = max(value * width, 1)
        r = min(4, length / 2)
        label = fabric if len(fabric) <= 22 else fabric[:21] + "…"
        tip = f"{fabric}: {value:.2f}, held {_held(config, forces)} of {len(forces)} pulls"
        parts.append(
            f'<text x="{left - 10}" y="{y + 13}" text-anchor="end">{escape(label)}</text>'
            f'<path class="bar" data-tip="{escape(tip)}" d="M{left} {y}h{length - r:.1f}'
            f"a{r:.1f} {r:.1f} 0 0 1 {r:.1f} {r:.1f}v{18 - 2 * r:.1f}"
            f'a{r:.1f} {r:.1f} 0 0 1 -{r:.1f} {r:.1f}H{left}z"/>'
            f'<text class="value" x="{left + length + 6:.1f}" y="{y + 13}">{value:.2f}</text>'
        )
    height = row * len(parts)
    return (
        f'<div class="scroll"><svg viewBox="0 0 {left + width + 50} {height + 6}" role="img" '
        f'aria-label="Score of each fabric">{"".join(parts)}'
        f'<line class="axis" x1="{left}" x2="{left}" y1="0" y2="{height}"/></svg></div>'
    )


def _fabric_table(config: Config, best: Result) -> str:
    rows = "".join(
        f"<tr><th>{escape(fabric)}{_worst_mark(fabric, best)}</th>"
        f"<td>{_held(config, forces)} of {len(forces)}</td>"
        f"<td>{sum(forces) / len(forces):.1f} N</td><td>{min(forces):.1f} N</td></tr>"
        for fabric, forces in best.pulls.items()
    )
    return (
        "<table><thead><tr><th>Fabric</th><td>Held at target</td><td>Average force</td>"
        f"<td>Weakest pull</td></tr></thead>{rows}</table>"
    )


def _worst_mark(fabric: str, best: Result) -> str:
    if fabric != best.score.worst_fabric or best.score.worst >= 1:
        return ""
    return ' <span class="weak">▼ weakest</span>'


def _ranking_table(ranking: list[Result]) -> str:
    rows = []
    for result in ranking:
        shape = ", ".join(f"{name} {value:g}" for name, value in result.design.items())
        state = (
            f"✕ failed: {escape(result.failed)}"
            if result.failed is not None
            else f"{escape(result.score.worst_fabric)} ({result.score.worst:.2f})"
        )
        rows.append(
            f"<tr><th>{result.id}</th><td>{result.score.total:.2f}</td><td>{state}</td>"
            f"<td>{result.stage}</td><td class='wide'>{escape(result.template)}: "
            f"{escape(shape)}</td></tr>"
        )
    return (
        "<div class='scroll'><table><thead><tr><th>Design</th><td>Score</td><td>Weakest fabric</td>"
        f"<td>Stage</td><td class='wide'>Shape, mm</td></tr></thead>{''.join(rows)}</table></div>"
    )


def _progress_chart(ranking: list[Result]) -> str:
    results = sorted(ranking, key=lambda result: result.id)
    left, top, width, height = 44, 26, 640, 220
    last = max(results[-1].id, 2)

    def px(number: float) -> float:
        return left + 8 + (number - 1) / (last - 1) * (width - 16)

    def py(value: float) -> float:
        return top + (1 - value) * height

    grid = "".join(
        f'<line class="grid" x1="{left}" x2="{left + width}" y1="{py(v):.1f}" y2="{py(v):.1f}"/>'
        f'<text x="{left - 8}" y="{py(v) + 4:.1f}" text-anchor="end">{v:g}</text>'
        for v in (0, 0.25, 0.5, 0.75, 1)
    )
    stages = ""
    for number, group in groupby(results, key=lambda result: result.stage):
        x = px(next(group).id - 0.5) if number != results[0].stage else left
        if number != results[0].stage:
            stages += (
                f'<line class="stage" x1="{x:.1f}" x2="{x:.1f}" y1="{top}" y2="{top + height}"/>'
            )
        stages += f'<text x="{x + 4:.1f}" y="{top - 8}">stage {number}</text>'
    best, path, dots = 0.0, "", ""
    for index, result in enumerate(results):
        value = result.score.total
        x = px(result.id)
        path += f"M{x:.1f} {py(value):.1f}" if index == 0 else f"H{x:.1f}"
        if value > best and index:
            path += f"V{py(value):.1f}"
        best = max(best, value)
        failed = f", failed: {result.failed}" if result.failed is not None else ""
        tip = f"Design {result.id}: score {value:.2f}, best so far {best:.2f}{failed}"
        dots += f'<circle data-tip="{escape(tip)}" cx="{x:.1f}" cy="{py(value):.1f}" r="4"/>'
    path += f"H{left + width}"
    bottom = top + height
    return (
        '<p class="legend"><span class="dot"></span>score of each design'
        '<span class="line"></span>best so far</p>'
        f'<div class="scroll"><svg viewBox="0 0 {left + width + 40} {bottom + 40}" role="img" '
        f'aria-label="Score of each design and the best score so far">{grid}{stages}'
        f'{dots}<path class="best" d="{path}"/>'
        f'<text class="value" x="{left + width + 5}" y="{py(best) + 4:.1f}">{best:.2f}</text>'
        f'<text x="{px(1):.1f}" y="{bottom + 18}" text-anchor="middle">1</text>'
        f'<text x="{px(last):.1f}" y="{bottom + 18}" text-anchor="middle">{last}</text>'
        f'<text x="{left + width / 2}" y="{bottom + 34}" text-anchor="middle">design number</text>'
        "</svg></div>"
    )


def _history(lab: Lab) -> str:
    rows: list[tuple[str, str, str]] = []
    previous: dict[str, Any] | None = None
    proposed = [0, 0]  # Designs and batches since the last human decision.
    stage = 0

    def flush(time: str) -> None:
        if proposed[0]:
            text = (
                f"Proposed {_count(proposed[0], 'design')} in {_count(proposed[1], 'batch', 'es')}"
            )
            rows.append((time, "program", text))
            proposed[:] = [0, 0]

    time = ""
    for event in lab.journal.read():
        if event["type"] == "batch_proposed":
            proposed[0] += len(event["designs"])
            proposed[1] += 1
        elif event["type"] == "stage_started":
            flush(time)
            stage += 1
            # Through Config, so that settings added in later versions are not shown as changes.
            settings = _flat(Config.from_dict(event["config"]).to_dict())
            text = f"Started stage {stage}" + (f": {event['note']}" if event["note"] else "")
            if previous is not None:
                text += f" ({_difference(previous, settings)})"
            previous = settings
            rows.append((event["time"], "human", text))
        elif event["type"] == "check_started":
            flush(time)
            who = "designs " + ", ".join(str(number) for number in event["designs"])
            who += " and the current fingertip" if event["current"] else ""
            pulls = _count(event["repeats"], "pull")
            text = f"Started check {event['check']}: {who}, {pulls} per fabric"
            rows.append((event["time"], "human", text))
        elif event["type"] == "check_extended":
            flush(time)
            text = f"Extended check {event['check']} to {event['repeats']} pulls per fabric"
            rows.append((event["time"], "human", text))
        elif event["type"] == "design_failed":
            flush(time)
            rows.append(
                (event["time"], "human", f"Design {event['design']} failed: {event['reason']}")
            )
        elif event["type"] == "failure_withdrawn":
            flush(time)
            text = f"Design {event['design']} is no longer marked as failed"
            rows.append((event["time"], "human", text))
        time = event["time"]
    flush(time)
    body = "".join(
        f"<tr><th>{escape(when[:16].replace('T', ' '))}</th><td>{who}</td>"
        f"<td class='wide'>{escape(text)}</td></tr>"
        for when, who, text in rows
    )
    return (
        "<div class='scroll'><table><thead><tr><th>Time, UTC</th><td>Who</td>"
        f"<td class='wide'>Decision</td></tr></thead>{body}</table></div>"
    )


def _flat(value: Any, prefix: str = "") -> dict[str, Any]:
    if not isinstance(value, dict) or not value:
        return {prefix: value}
    flat: dict[str, Any] = {}
    for key, inner in value.items():
        flat.update(_flat(inner, f"{prefix}.{key}" if prefix else key))
    return flat


def _difference(old: dict[str, Any], new: dict[str, Any]) -> str:
    changes = []
    for key in dict.fromkeys([*old, *new]):
        name = key.removeprefix("shape.parameters.").removeprefix("fabrics.")
        if key not in new:
            changes.append(f"{name} removed")
        elif key not in old:
            changes.append(f"{name} added" + (f": {new[key]}" if new[key] else ""))
        elif old[key] != new[key]:
            changes.append(f"{name}: {old[key]} → {new[key]}")
    return "; ".join(changes)


_STYLE = """
:root { color-scheme: light; --surface:#fff; --page:#f9f9f9; --ink:#191919; --muted:#666;
  --grid:#e7e7e7; --axis:#c2c2c2; --series:#257de0; --rest:#9c9c9c; --warn:#fbb315; }
@media (prefers-color-scheme: dark) { :root { color-scheme: dark; --surface:#191919;
  --page:#0b0b0b; --ink:#efefef; --muted:#9c9c9c; --grid:#303030; --axis:#474747;
  --series:#338ced; --rest:#777; } }
* { box-sizing: border-box; }
body { margin: 0 auto; max-width: 860px; padding: 32px 16px 64px; background: var(--page);
  color: var(--ink); font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
h1 { font-size: 26px; margin: 0; overflow-wrap: anywhere; } h2 { font-size: 18px; margin: 0 0 8px; }
header p, .note, figcaption { color: var(--muted); margin: 4px 0 0; }
section { background: var(--surface); border-radius: 12px; padding: 20px; margin-top: 16px; }
.warning { border-left: 4px solid var(--warn); background: var(--surface); padding: 12px 16px;
  margin: 16px 0 0; border-radius: 4px; }
svg { width: 100%; height: auto; display: block; } svg text { fill: var(--muted); font-size: 12px;
  font-variant-numeric: tabular-nums; } svg .value { fill: var(--ink); }
.scroll > svg { min-width: 560px; }
.pair { display: flex; flex-wrap: wrap; gap: 24px; align-items: center; margin: 12px 0; }
figure { flex: 1 1 320px; margin: 0; } .profile { max-height: 260px; }
.profile polygon { fill: var(--series); }
.bar { fill: var(--series); } .axis { stroke: var(--axis); } .grid { stroke: var(--grid); }
.stage { stroke: var(--axis); }
circle { fill: var(--rest); stroke: var(--surface); stroke-width: 2; }
.best { fill: none; stroke: var(--series); stroke-width: 2; stroke-linejoin: round;
  pointer-events: none; }
.legend { color: var(--muted); font-size: 13px; margin: 0 0 8px; }
.legend span { display: inline-block; margin-right: 6px; vertical-align: middle; }
.legend .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--rest); }
.legend .line { width: 18px; height: 2px; background: var(--series); margin-left: 18px; }
table { border-collapse: collapse; font-variant-numeric: tabular-nums; font-size: 14px; }
th, td { text-align: left; padding: 6px 16px 6px 0; border-bottom: 1px solid var(--grid);
  vertical-align: top; font-weight: 400; }
td { overflow-wrap: break-word; }
thead { color: var(--muted); } .wide { min-width: 260px; } .scroll { overflow-x: auto; }
section > table, .scroll > table { width: 100%; }
.weak { white-space: nowrap; color: var(--muted); font-size: 12px; }
details { margin-top: 12px; } summary { cursor: pointer; }
#tip { position: fixed; pointer-events: none; background: var(--ink); color: var(--surface);
  padding: 4px 8px; border-radius: 6px; font-size: 13px; max-width: 280px; }
"""

_JS = """
const tip = document.getElementById("tip");
document.addEventListener("pointermove", (event) => {
  const mark = event.target.closest("[data-tip]");
  tip.hidden = !mark;
  if (!mark) return;
  tip.textContent = mark.dataset.tip;
  tip.style.left = Math.min(event.clientX + 12, innerWidth - tip.offsetWidth - 8) + "px";
  tip.style.top = Math.max(event.clientY - tip.offsetHeight - 10, 8) + "px";
});
"""

_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>{style}</style>
</head>
<body>
{body}
<div id="tip" hidden></div>
<script>
{js}</script>
</body>
</html>
"""
