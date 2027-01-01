import csv
import json
import re

import numpy as np
import pytest
import yaml

from margo_ai import shapes
from margo_ai.cli import main
from margo_ai.compare import Comparison, more_pulls
from margo_ai.lab import Lab, LabError

FORCE = {"1": 20, "2": 40, "3": 35, "4": 30, "current": 25}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def fill(path, force):
    data = read(path)
    for row in data:
        value = force(row)
        row["held_force_n"] = "" if value is None else value
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, data[0].keys())
        writer.writeheader()
        writer.writerows(data)


def typical(row):
    """Close to FORCE, with a little scatter."""
    return FORCE[row["design"]] + (int(row["repeat"]) % 3 - 1)


def edit(lab, change):
    path = lab.folder / "experiment.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    change(raw)
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return Lab(lab.folder)


@pytest.fixture
def lab(tmp_path, raw):
    """Four designs tested by hand; 2, 3 and 4 are the best."""
    raw.update(tester="manual", fabrics=["towel", "jeans"])
    (tmp_path / "experiment.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    lab = Lab(tmp_path)
    path, _ = lab.suggest()
    fill(path, typical)
    lab.record(path)
    return lab


@pytest.fixture
def simulated(tmp_path, raw):
    (tmp_path / "experiment.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    lab = Lab(tmp_path)
    lab.run(12)
    return lab


@pytest.fixture
def call(capsys):
    def run(*args, code=0):
        assert main([str(a) for a in args]) == code
        out, err = capsys.readouterr()
        return err if code else out

    return run


# Plates


def corners(path):
    data = np.frombuffer(path.read_bytes()[84:], dtype=np.uint8).reshape(-1, 50)
    return data[:, 12:48].copy().view("<f4").reshape(-1, 3)


def test_suggest_lays_the_batch_out_on_a_plate(lab):
    (plate,) = lab.plates(1)
    assert plate == lab.folder / "plates/batch-001-1.stl"
    single = sum(len(corners(p)) for p in lab.folder.glob("designs/*/*.stl"))
    points = corners(plate)
    assert len(points) == single
    assert points.min(axis=0) == pytest.approx([5, 5, 0]) and points.max() < 215


def test_plate_size_can_change_without_a_new_stage(lab):
    lab.suggest()
    assert len(lab.plates(2)) == 1
    lab = edit(lab, lambda raw: raw.update(plate=[45, 50]))
    assert not lab.edited
    lab.suggest()
    assert len(lab.plates(2)) > 1
    lab = edit(lab, lambda raw: raw.update(plate=[220, 220]))
    lab.suggest()
    assert len(lab.plates(2)) == 1


def test_small_plate_is_refused_before_anything_is_proposed(lab):
    lab = edit(lab, lambda raw: raw.update(plate=[30, 30]))
    with pytest.raises(LabError, match="30 x 30 mm plate"):
        lab.suggest()
    assert len(Lab(lab.folder).tested) == 4


def test_journal_of_version_0_1_still_opens(lab):
    lines = lab.journal.path.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    del first["config"]["plate"]
    lab.journal.path.write_text("\n".join([json.dumps(first), *lines[1:]]) + "\n")
    again = Lab(lab.folder)
    assert not again.edited and len(again.ranking()) == 4


# Checks


def test_check_asks_for_the_best_designs_and_the_current_fingertip(lab):
    path, new = lab.confirm(top=3, repeats=5)
    assert new and path == lab.folder / "sheets/check-001.csv"
    data = read(path)
    assert list(dict.fromkeys(row["design"] for row in data)) == ["2", "3", "4", "current"]
    assert len(data) == 4 * 2 * 5 and {row["check"] for row in data} == {"1"}


def test_check_is_judged_only_by_its_own_pulls(lab):
    before = [(r.id, r.score, r.pulls) for r in lab.ranking()]
    learned = lab.learned()
    path, _ = lab.confirm(top=3, repeats=5)
    assert lab.outcome() is None
    FAKE = {"2": 24, "3": 40, "4": 24, "current": 25}
    fill(path, lambda row: FAKE[row["design"]] + int(row["repeat"]) % 2)
    result = lab.record(path)
    assert (result.added, result.missing, result.check) == (40, 0, 1)
    outcome = Lab(lab.folder).outcome()
    assert outcome.pick.who == 3 and outcome.pick.gap.low > 0
    assert outcome.pick.score.total == pytest.approx(0.812)
    assert "Design 3 is better than your current fingertip" in outcome.verdict()
    assert [(r.id, r.score, r.pulls) for r in lab.ranking()] == before
    assert lab.learned() == learned


@pytest.mark.parametrize(
    "design, current, words", [(30, 30, "No clear difference"), (20, 40, "worse than your current")]
)
def test_other_verdicts(lab, design, current, words):
    path, _ = lab.confirm(top=2, repeats=3)
    level = {"current": current}
    fill(path, lambda row: level.get(row["design"], design) + int(row["repeat"]) * 2)
    lab.record(path)
    assert words in lab.outcome().verdict()


def test_half_filled_check_waits_and_keeps_its_sheet(lab):
    path, _ = lab.confirm(top=2, repeats=2)
    fill(path, lambda row: typical(row) if row["design"] == "2" else None)
    assert lab.record(path).missing == 8
    before = path.read_bytes()
    assert lab.confirm(top=2, repeats=2) == (path, False)
    assert path.read_bytes() == before
    outcome = lab.outcome()
    assert [e.who for e in outcome.entrants] == [2] and outcome.current is None
    assert outcome.waiting == [3, "current"]
    assert "best" not in outcome.verdict() and "3, the current fingertip" in outcome.verdict()
    path.unlink()
    lab.confirm(top=2, repeats=2)
    assert sum(row["held_force_n"] != "" for row in read(path)) == 4


def test_check_without_a_current_fingertip(lab):
    path, _ = lab.confirm(top=2, repeats=2, current=False)
    assert {row["design"] for row in read(path)} == {"2", "3"}
    fill(path, typical)
    lab.record(path)
    assert lab.outcome().current is None
    assert "Design 2 did best in the new pulls" in lab.outcome().verdict()


def test_check_can_be_extended(lab):
    path, _ = lab.confirm(top=2, repeats=2)
    with pytest.raises(LabError, match="unfinished"):
        lab.extend(3)
    fill(path, typical)
    lab.record(path)
    first = lab.outcome()
    more = lab.extend(3)
    assert more == lab.folder / "sheets/check-001-2.csv"
    assert sorted({row["repeat"] for row in read(more)}) == ["3", "4", "5"]
    # Until the new sheet is filled, the earlier verdict stands.
    assert lab.outcome() == first
    assert lab.confirm(top=2, repeats=2) == (more, False)
    fill(more, typical)
    lab.record(more)
    assert len(lab.outcome().pick.pulls["towel"]) == 5


def test_new_check_replaces_an_abandoned_one(lab):
    path, _ = lab.confirm(top=2, repeats=2)
    second, new = lab.confirm(top=3, repeats=2, new=True)
    assert new and second != path
    fill(path, typical)
    lab.record(path)
    assert lab.outcome().check.number == 1  # Late results are not lost.
    fill(second, typical)
    lab.record(second)
    assert lab.outcome().check.number == 2


def test_design_that_breaks_during_a_check_leaves_it(lab):
    path, _ = lab.confirm(top=2, repeats=2)
    fill(path, lambda row: None if row["design"] == "2" else typical(row))
    assert lab.record(path).missing == 4
    lab.fail(2, "teeth wore down")
    outcome = lab.outcome()
    assert [e.who for e in outcome.entrants] == [3] and outcome.failed == [2]
    assert lab.confirm(top=2, repeats=2)[1] is True


def test_check_belongs_to_its_conditions(lab):
    path, _ = lab.confirm(top=2, repeats=2)
    fill(path, typical)
    lab.record(path)
    lab = edit(lab, lambda raw: raw["test"].update(target_force=30))
    with pytest.raises(LabError, match="revise"):
        lab.confirm(top=2, repeats=2)
    lab.revise("lighter parts")
    assert lab.outcome() is None
    with pytest.raises(LabError, match="no results"):
        lab.confirm(top=2, repeats=2)
    with pytest.raises(LabError, match="no check"):
        lab.extend(2)


@pytest.mark.parametrize(
    "column, value, message",
    [
        ("check", "7", "check 7"),
        ("check", "", "check"),
        ("design", "1", "design 1 is not part of check 1"),
        ("repeat", "9", "repeat"),
        ("fabric", "silk", "silk"),
    ],
)
def test_bad_check_rows_import_nothing(lab, column, value, message):
    path, _ = lab.confirm(top=2, repeats=2)
    fill(path, typical)
    data = read(path)
    data[2][column] = value
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, data[0].keys())
        writer.writeheader()
        writer.writerows(data)
    before = lab.journal.path.read_bytes()
    with pytest.raises(LabError, match=f"line 4.*{message}"):
        lab.record(path)
    assert lab.journal.path.read_bytes() == before


def test_check_sheet_without_its_column_never_touches_the_search(lab):
    path, _ = lab.confirm(top=2, repeats=2, current=False)
    fill(path, lambda row: 1)
    text = path.read_text(encoding="utf-8")
    path.write_text("\n".join(line.partition(",")[2] for line in text.splitlines()))
    before = lab.journal.path.read_bytes()
    with pytest.raises(LabError, match="column check"):
        lab.record(path)
    assert lab.journal.path.read_bytes() == before


def test_search_sheet_can_still_be_corrected_during_a_check(lab):
    lab.confirm(top=2, repeats=2)
    path = lab.sheet(1)
    fill(path, lambda row: 11)
    assert lab.record(path).corrected == 16


def test_search_goes_on_after_a_check(lab):
    path, _ = lab.confirm(top=2, repeats=2)
    sheet, new = lab.suggest()
    assert new and sheet == lab.sheet(2)
    assert lab.latest_sheet() == sheet
    assert lab.confirm(top=2, repeats=2) == (path, False)


def test_simulated_check_runs_at_once(simulated):
    assert simulated.confirm(top=3, repeats=5) == (None, True)
    outcome = simulated.outcome()
    assert len(outcome.entrants) == 3 and outcome.current is None
    searched = {r.id: r.pulls for r in simulated.ranking()}
    assert all(e.pulls["towel"][:2] != searched[e.who]["towel"] for e in outcome.entrants)
    assert simulated.extend(5) is None
    assert len(simulated.outcome().pick.pulls["towel"]) == 10


# Commands and the report


def test_check_from_the_command_line(call, lab):
    folder = lab.folder
    out = call("confirm", folder, "--top", 2, "--pulls", 3)
    path = folder / "sheets/check-001.csv"
    assert str(path) in out and "2, 3" in out and "current" in out
    assert "Waiting for 18 pulls of check 1" in call("status", folder)
    fill(path, typical)
    out = call("record", folder)
    assert "Design 2 is better than your current fingertip" in out
    assert "Batch complete" not in out
    call("report", folder)
    html = (folder / "report.html").read_text(encoding="utf-8")
    assert "Checked with new pulls" in html and "Design 2 is better" in html
    assert "repeat the test before" not in html
    assert "Started check 1" in html
    assert "already checked" not in call("confirm", folder, "--more", 2)
    assert (folder / "sheets/check-001-2.csv").exists()


def test_unclear_check_says_what_to_do_next(call, lab):
    path, _ = lab.confirm(top=1, repeats=3)
    level = {"2": [30, 33, 36], "current": [25, 28, 31]}
    fill(path, lambda row: level[row["design"]][int(row["repeat"]) - 1])
    out = call("record", lab.folder)
    assert "No clear difference" in out
    lab = Lab(lab.folder)
    extra = lab.outcome().more
    assert extra and f"about {extra} more pulls" in out and f"--more {extra}" in out
    # One look later the same gap has to pass a slightly stricter test.
    assert lab.outcome().more > more_pulls(lab.outcome().pick.gap, 3)


def test_report_points_out_a_better_unchecked_design(call, lab):
    path, _ = lab.confirm(top=2, repeats=2)
    fill(path, typical)
    lab.record(path)
    sheet, _ = lab.suggest()
    fill(sheet, lambda row: 49)
    lab.record(sheet)
    call("report", lab.folder)
    html = (lab.folder / "report.html").read_text(encoding="utf-8")
    assert re.search(r"Design \d+ has scored higher in the search and is not checked yet", html)


@pytest.mark.parametrize("option", ["--top", "--pulls", "--more"])
def test_senseless_numbers_are_refused(call, lab, option):
    with pytest.raises(SystemExit):
        main(["confirm", str(lab.folder), option, "0"])


# Found in review


def add_rows(path, force, designs):
    fill(path, lambda row: force(row) if row["design"] in designs else None)


def test_unfinished_check_is_not_presented_as_a_result(call, lab):
    path, _ = lab.confirm(top=3, repeats=2)
    add_rows(path, typical, {"4"})
    lab.record(path)
    for out in (call("status", lab.folder), call("report", lab.folder)):
        assert "did best" not in out
    html = (lab.folder / "report.html").read_text(encoding="utf-8")
    assert "Check 1 is not finished" in html and "Best design so far: 2" in html
    assert "Best of the checked" not in html and "repeat the test before" in html


def test_leftover_check_sheet_is_not_taken_for_a_new_one(lab):
    journal = lab.journal.path.read_bytes()
    path, _ = lab.confirm(top=2, repeats=2)
    fill(path, typical)
    lab.record(path)
    lab.journal.path.write_bytes(journal)
    with pytest.raises(LabError, match="check-001.csv already exists"):
        Lab(lab.folder).confirm(top=2, repeats=2)
    assert lab.journal.path.read_bytes() == journal


def test_sheet_gets_the_rows_of_a_design_that_came_back(lab):
    path, _ = lab.confirm(top=2, repeats=2)
    fill(path, typical)
    lab.record(path)
    lab.fail(2, "worn")
    more = lab.extend(2)
    lab.unfail(2)
    fill(more, typical)
    lab.record(more)
    assert lab.confirm(top=2, repeats=2) == (more, False)
    data = read(more)
    assert [r["design"] for r in data if not r["held_force_n"]] == ["2"] * 4
    assert sum(r["held_force_n"] != "" for r in data) == 8
    fill(more, typical)
    assert lab.record(more).missing == 0


def test_check_without_working_designs_is_over(lab):
    lab.confirm(top=1, repeats=2)
    lab.fail(2, "broke")
    path, new = lab.confirm(top=1, repeats=2)
    assert new and {row["design"] for row in read(path)} == {"3", "current"}


def test_plate_of_a_resumed_batch_holds_only_what_is_left_to_print(call, lab):
    sheet, _ = lab.suggest()
    add_rows(sheet, lambda row: 30, {"5"})
    lab.record(sheet)
    lab.fail(6, "snapped")
    out = call("suggest", lab.folder)
    assert "laid out for the printer" in out and "7, 8" in out
    singles = [p for n in (7, 8) for p in (lab.folder / f"designs/{n:04d}").iterdir()]
    (plate,) = lab.plates(2)
    assert len(corners(plate)) == sum(len(corners(p)) for p in singles)
    add_rows(sheet, lambda row: 30 if row["repeat"] == "1" else None, {"7", "8"})
    lab.record(sheet)
    assert "laid out for the printer" not in call("suggest", lab.folder)


def test_models_carry_their_own_number(lab):
    for number in (1, 4):
        design = lab.tested[number].design
        expected = shapes.build("ridges", design, lab.active.mount, number)
        for finger, mesh in expected.items():
            points = corners(lab.folder / f"designs/{number:04d}/{finger}.stl")
            assert points == pytest.approx(
                mesh.vertices[mesh.triangles].reshape(-1, 3).astype("<f4")
            )


def test_resumed_batch_of_version_0_1_gets_numbers(lab):
    sheet, _ = lab.suggest()
    path = lab.folder / "designs/0005/finger_a.stl"
    numbered = path.read_bytes()
    path.write_bytes(b"without a number")
    assert lab.suggest() == (sheet, False)
    assert path.read_bytes() == numbered


def test_thin_fingertips_are_announced(call, tmp_path, raw):
    raw.update(tester="manual", fabrics=["towel"], mount=None, batch_size=2)
    raw["shape"]["parameters"]["base"] = 2
    (tmp_path / "experiment.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert "mark by hand: 1, 2" in call("suggest", tmp_path)


def test_check_overtaken_by_a_revision_is_explained(call, lab):
    path, _ = lab.confirm(top=1, repeats=2)
    fill(path, typical)
    edit(lab, lambda raw: raw["test"].update(target_force=30))
    assert "check 1" in call("revise", lab.folder, "lighter").lower()
    assert "check 1" in call("status", lab.folder).lower()
    assert "earlier test conditions" in call("record", lab.folder, path)


def test_record_names_the_sheet_it_read(call, lab):
    path, _ = lab.confirm(top=1, repeats=2)
    fill(path, typical)
    assert str(path) in call("record", lab.folder)


def test_more_does_not_swallow_other_options(call, lab):
    path, _ = lab.confirm(top=1, repeats=2)
    fill(path, typical)
    lab.record(path)
    for extra in (["--pulls", "9"], ["--top", "2"], ["--without-current"]):
        assert "--more" in call("confirm", lab.folder, "--more", 2, *extra, code=2)


def test_one_pull_is_not_a_check(lab):
    with pytest.raises(SystemExit):
        main(["confirm", str(lab.folder), "--pulls", "1"])


def test_every_design_and_every_look_widens_the_range(lab):
    def force(row):
        return {"current": 25}.get(row["design"], 30) + 2 * (int(row["repeat"]) % 3)

    def expected(outcome, chances):
        tips = {e.who: e.pulls for e in [*outcome.entrants, outcome.current]}
        order = [who for who in outcome.check.who if who in tips]
        same = Comparison({who: tips[who] for who in order}, 50, 0.5)
        return same.lead(outcome.pick.who, "current", chances)

    path, _ = lab.confirm(top=3, repeats=3)
    fill(path, force)
    lab.record(path)
    assert lab.outcome().pick.gap == expected(lab.outcome(), 3)
    more = lab.extend(3)
    fill(more, force)
    lab.record(more)
    assert lab.outcome().pick.gap == expected(lab.outcome(), 3 * 2)
