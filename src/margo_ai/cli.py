"""The margo command."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

from . import shapes
from .check import CURRENT, Outcome
from .config import TESTERS, ConfigError
from .journal import JournalError
from .lab import EXPERIMENT, Lab, LabError
from .optimizer import SpaceExhausted
from .report import SIMULATED, render

EXAMPLE = """\
# A margo.ai experiment. Lengths are in millimetres, forces in newtons.
name: {name}

# simulator: try the loop without hardware. Its numbers are not real measurements.
# manual:    print the designs, pull the fabric yourself, fill in a sheet.
tester: {tester}

shape:
  template: {template}  # ridges: straight teeth. waves: fingertips that interlock.
  parameters:
    # One number is fixed. A range [low, high] is searched.
    width: 20
    length: 30
    base: 6             # thickness under the teeth
    edge_radius: 1
    depth: [0.4, 3]     # height of the teeth
    pitch: [1.5, 8]     # distance from tooth to tooth
{crest}
# Two screw holes in the back. Remove this section for a plain back.
mount:
  hole_diameter: 2.5
  hole_depth: 4
  hole_spacing: 14

test:
  grip_force: 40        # how hard the gripper squeezes
  target_force: 50      # a pull held at this force counts as a full success
  repeats: 3            # pulls per fabric for each design

# 0 scores the average over fabrics, 1 scores only the worst fabric.
worst_fabric_weight: 0.5
batch_size: 4           # designs printed and tested together
plate: [220, 220]       # sides of your printer's plate; can be changed at any time
seed: 1

{fabrics}"""
CREST = "    crest: [0.4, 2]     # flat top of a tooth\n"
FABRICS = {
    "manual": "fabrics:\n  - towel\n  - cotton twill\n  - denim\n",
    "simulator": (
        "# Properties used only by the simulator. These values are invented.\n"
        "fabrics:\n"
        "  towel: {friction: 0.40, thickness: 2.0, bend_length: 1.0}\n"
        "  cotton twill: {friction: 0.32, thickness: 0.6, bend_length: 1.8}\n"
        "  denim: {friction: 0.22, thickness: 1.0, bend_length: 3.5}\n"
    ),
}


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        args.action(args)
    except (ConfigError, LabError, JournalError, OSError) as error:
        return _complain(str(error))
    except SpaceExhausted as error:
        return _complain(f"{error}. Widen a range and run 'margo revise', or finish here")
    except KeyboardInterrupt:
        print("\nStopped. Progress is saved; run the same command to continue.", file=sys.stderr)
        return 130
    return 0


def _complain(message: str) -> int:
    print("margo: " + " ".join(message.split()), file=sys.stderr)
    return 2


def _quoted(folder: Path) -> str:
    return shlex.quote(str(folder))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="margo", description="Design, print, test and improve gripper fingertips."
    )
    commands = parser.add_subparsers(required=True, metavar="command")

    def command(name: str, action, help: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=help, description=help)
        sub.add_argument("folder", type=Path, help="experiment folder")
        sub.set_defaults(action=action)
        return sub

    init = command("init", _init, "create a new experiment")
    init.add_argument("--tester", choices=TESTERS, default="simulator")
    init.add_argument("--template", choices=list(shapes.TEMPLATES), default="ridges")
    run = command("run", _run, "run the loop in the simulator")
    run.add_argument(
        "--designs", type=int, default=40, help="stop at this many designs in total (default 40)"
    )
    command("suggest", _suggest, "propose designs to print and test by hand")
    record = command("record", _record, "import a filled result sheet")
    record.add_argument("sheet", type=Path, nargs="?", help="default: the latest sheet")
    confirm = command("confirm", _confirm, "pull the best designs again and judge them afresh")
    confirm.add_argument(
        "--top", type=_count, metavar="N", help="how many designs to check (default 3)"
    )
    confirm.add_argument(
        "--pulls",
        type=_several,
        metavar="N",
        help="pulls per fabric, at least 2 (default 5)",
    )
    confirm.add_argument(
        "--without-current",
        action="store_true",
        help="do not compare with the fingertip already on your gripper",
    )
    again = confirm.add_mutually_exclusive_group()
    again.add_argument(
        "--more", type=_count, metavar="N", help="add N pulls per fabric to the latest check"
    )
    again.add_argument(
        "--new", action="store_true", help="start over although a check is unfinished"
    )
    fail = command("fail", _fail, "mark a design that could not be printed or tested")
    fail.add_argument("design", type=int)
    fail.add_argument("reason")
    unfail = command("unfail", _unfail, "take back a mistaken 'fail'")
    unfail.add_argument("design", type=int)
    revise = command("revise", _revise, f"continue with an edited {EXPERIMENT}")
    revise.add_argument("reason", help="why you changed it; goes into the history")
    command("status", _status, "show progress and the best designs")
    command("report", _report, "write report.html")
    return parser


def _count(text: str) -> int:
    try:
        number = int(text)
    except ValueError:
        number = 0
    if number < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a whole number of at least 1")
    return number


def _several(text: str) -> int:
    number = _count(text)
    if number < 2:
        raise argparse.ArgumentTypeError(
            "one pull cannot show how much pulls scatter; use 2 or more"
        )
    return number


def _init(args) -> None:
    path = args.folder / EXPERIMENT
    if path.exists():
        raise LabError(f"{path} already exists")
    args.folder.mkdir(parents=True, exist_ok=True)
    text = EXAMPLE.format(
        name=json.dumps(args.folder.resolve().name, ensure_ascii=False),
        tester=args.tester,
        template=args.template,
        crest=CREST if args.template == "ridges" else "",
        fabrics=FABRICS[args.tester],
    )
    path.write_text(text, encoding="utf-8")
    step = "run" if args.tester == "simulator" else "suggest"
    print(f"Created {path}\nEdit it, then: margo {step} {_quoted(args.folder)}")


def _run(args) -> None:
    lab = Lab(args.folder)
    before = len(lab.ranking())

    def progress(tested, score) -> None:
        print(
            f"design {tested.id:>4}  score {score.total:.2f}  "
            f"weakest: {score.worst_fabric} ({score.worst:.2f})"
        )

    lab.run(args.designs, progress)
    if len(lab.ranking()) == before:
        print(f"The experiment already has {len(lab.tested)} designs; raise --designs to go on.")
    _status(args)


def _suggest(args) -> None:
    lab = Lab(args.folder)
    path, new = lab.suggest()
    waiting = lab.pending()
    ids = ", ".join(str(tested.id) for tested in waiting)
    if new:
        print(f"Print designs {ids}, one pair of fingertips each.")
    else:
        print(f"The current batch is not finished. Still waiting for designs {ids}.")
    unprinted = lab.unprinted()
    if unprinted:
        which = "All of them" if len(unprinted) == len(waiting) else "Those without any pulls"
        plates = ", ".join(str(path) for path in lab.plates(waiting[0].batch))
        print(f"{which}, laid out for the printer: {plates}")
        print(f"Each pair on its own: {args.folder / 'designs'}")
    bare = [str(t.id) for t in unprinted if not shapes.label_fits(t.design, t.id)]
    if bare:
        print(f"Too thin for an engraved number, mark by hand: {', '.join(bare)}")
    _print_how_to_record(args, lab, path)
    print(f'If a print fails: margo fail {_quoted(args.folder)} NUMBER "reason"')


def _print_how_to_record(args, lab: Lab, path: Path) -> None:
    print(f"Write the highest force each pull held, in newtons, into {path}")
    which = "" if path == lab.latest_sheet() else f" {_quoted(path)}"
    print(f"Then: margo record {_quoted(args.folder)}{which}")


def _confirm(args) -> None:
    lab = Lab(args.folder)
    if args.more:
        if args.top or args.pulls or args.without_current:
            raise LabError(
                "--more adds pulls to the latest check as it is; use it without the rest"
            )
        path, started = lab.extend(args.more), True
    else:
        path, started = lab.confirm(
            args.top or 3, args.pulls or 5, not args.without_current, args.new
        )
    if path is None:
        _print_outcome(args, lab.outcome())
        print(SIMULATED)
        return
    check = lab.open_check()
    who = list(dict.fromkeys(who for who, _, _ in lab.check_missing(check)))
    designs = ", ".join(str(w) for w in who if w != CURRENT)
    if not started:
        print(
            f"Check {check.number} is not finished, so its settings stay. To start over, add --new."
        )
    if designs:
        print(f"Pull these designs again, with the fingertips you already printed: {designs}.")
    if CURRENT in who:
        print(
            "Pull the fingertip now on your gripper in the same way, in the rows marked "
            f"'{CURRENT}'."
        )
        if not args.more:
            print("If there is none to compare with, add --new --without-current.")
    _print_how_to_record(args, lab, path)


def _print_outcome(args, outcome: Outcome) -> None:
    print(outcome.verdict())
    if outcome.more:
        print(f"To add them: margo confirm {_quoted(args.folder)} --more {outcome.more}")


def _record(args) -> None:
    lab = Lab(args.folder)
    sheet = args.sheet or lab.latest_sheet()
    result = lab.record(sheet)
    print(f"Read {sheet}")
    if not (result.added or result.corrected or result.unchanged):
        print(f"There are no filled rows in {sheet}")
        return
    print(f"Added {result.added}, corrected {result.corrected}, unchanged {result.unchanged}.")
    if result.cleared:
        print(f"{result.cleared} empty cells already had a recorded force; it was kept.")
    if result.missing:
        pulls = "pull" if result.missing == 1 else "pulls"
        where = "batch" if result.check is None else "check"
        print(f"{result.missing} {pulls} still missing in this {where}.")
    elif result.check is not None:
        outcome = lab.outcome()
        if outcome and outcome.check.number == result.check:
            _print_outcome(args, outcome)
        else:
            print(
                f"Check {result.check} is complete, but it does not count now: it was made under "
                "earlier test conditions, or a newer check has replaced it."
            )
    else:
        print(f"Batch complete. Next: margo suggest {_quoted(args.folder)}")


def _fail(args) -> None:
    Lab(args.folder).fail(args.design, args.reason)
    undo = f"margo unfail {_quoted(args.folder)} {args.design}"
    print(f"Design {args.design} is marked as failed and scores zero. To take it back: {undo}")


def _unfail(args) -> None:
    Lab(args.folder).unfail(args.design)
    print(f"Design {args.design} is no longer marked as failed.")


def _waiting(designs) -> str:
    ids = ", ".join(str(tested.id) for tested in designs)
    return f"results of design{'' if len(designs) == 1 else 's'} {ids}"


def _print_left_behind(lab: Lab) -> None:
    batches: dict[int, list] = {}
    for tested in lab.left_behind():
        batches.setdefault(tested.batch, []).append(tested)
    for batch, designs in batches.items():
        print(
            f"Unfinished from an earlier stage: {_waiting(designs)}. "
            f"You can still record them from {lab.sheet(batch)}"
        )
    check = lab.overtaken_check()
    if check:
        print(
            f"Check {check.number} was not finished before the test conditions changed, so it "
            "does not count now. Start a new one with 'margo confirm'."
        )


def _revise(args) -> None:
    lab = Lab(args.folder)
    lab.revise(args.reason)
    print(
        f"Stage {len(lab.stages)} started. "
        f"{len(lab.learned())} earlier results still apply to the new search."
    )
    _print_left_behind(lab)


def _status(args) -> None:
    lab = Lab(args.folder)
    ranking = lab.ranking()
    print(f"\n{lab.active.name}: stage {max(len(lab.stages), 1)}, {len(lab.tested)} designs")
    if lab.edited:
        print(f'{EXPERIMENT} was edited; run: margo revise {_quoted(args.folder)} "reason"')
    if lab.stages and lab.pending():
        print(f"Waiting for {_waiting(lab.pending())}")
    if lab.stages:
        _print_left_behind(lab)
    outcome = lab.outcome()
    if outcome and outcome.finished:
        print(f"Check {outcome.check.number}: {outcome.verdict()}")
    check = lab.open_check()
    if check:
        missing = len(lab.check_missing(check))
        print(f"Waiting for {missing} pulls of check {check.number}")
    if outcome and outcome.finished and ranking:
        print("Scores in the search, which tend to be a little too good:")
    for result in ranking[:3]:
        shape = ", ".join(f"{name} {result.design[name]:g}" for name in result.design)
        state = (
            f"weakest {result.score.worst_fabric} ({result.score.worst:.2f})"
            if result.failed is None
            else f"failed: {result.failed}"
        )
        print(f"  design {result.id}: score {result.score.total:.2f}, {state}; {shape}")
    if not ranking:
        print("No results under the current test conditions yet.")
    elif lab.active.tester == "simulator":
        print(SIMULATED)


def _report(args) -> None:
    html = render(Lab(args.folder))
    path = args.folder / "report.html"
    path.write_text(html, encoding="utf-8")
    print(f"Wrote {path}")
