import csv
import json

import pytest
import yaml

from margo_ai import lab as lab_module
from margo_ai.journal import JournalError
from margo_ai.lab import Lab, LabError


@pytest.fixture
def make(tmp_path, raw):
    def build(name="exp", **changes):
        folder = tmp_path / name
        folder.mkdir()
        raw.update(changes)
        save(folder, raw)
        return Lab(folder)

    return build


@pytest.fixture
def manual(make):
    return make(tester="manual", fabrics=["towel", "jeans"], batch_size=2)


def save(folder, raw):
    (folder / "experiment.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")


def edit(lab, change):
    path = lab.folder / "experiment.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    change(raw)
    save(lab.folder, raw)
    return Lab(lab.folder)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def fill(path, force, delimiter=",", encoding="utf-8", decimal="."):
    """Write the sheet back the way a spreadsheet program would."""
    data = rows(path)
    for row in data:
        value = force(row)
        row["held_force_n"] = "" if value is None else str(value).replace(".", decimal)
    with path.open("w", encoding=encoding, newline="") as file:
        writer = csv.DictWriter(file, data[0].keys(), delimiter=delimiter)
        writer.writeheader()
        writer.writerows(data)


def story(lab):
    """The journal without timestamps."""
    return [{k: v for k, v in event.items() if k != "time"} for event in lab.journal.read()]


# Simulator


def test_run_reaches_the_requested_number_and_writes_models(make):
    lab = make()
    lab.run(10)
    ranking = lab.ranking()
    assert len(ranking) == 10
    assert [r.score.total for r in ranking] == sorted(
        (r.score.total for r in ranking), reverse=True
    )
    assert all((lab.folder / f"designs/{i:04d}/finger_b.stl").exists() for i in range(1, 11))
    lab.run(10)
    assert len(lab.ranking()) == 10


def test_interrupted_run_continues_as_if_nothing_happened(make):
    whole, broken = make("a"), make("b")
    whole.run(16)
    broken.run(16)
    lines = broken.journal.path.read_bytes().splitlines(keepends=True)
    # Killed in the middle of the second batch, halfway through a line.
    broken.journal.path.write_bytes(b"".join(lines[:8]) + lines[8][:25])
    resumed = Lab(broken.folder)
    resumed.run(16)
    assert story(resumed) == story(whole)


# Manual


def test_suggest_does_not_overwrite_a_sheet_being_filled(manual):
    path, new = manual.suggest()
    assert new and len(rows(path)) == 2 * 2 * 2
    fill(path, lambda row: 30 if row["design"] == "1" else None)
    before = path.read_bytes()
    assert Lab(manual.folder).suggest() == (path, False)
    assert path.read_bytes() == before
    path.unlink()
    assert manual.suggest() == (path, False)
    assert len(rows(path)) == 8


def test_manual_loop(manual):
    path, _ = manual.suggest()
    fill(path, lambda row: 30 if row["design"] == "1" else None)
    result = manual.record(path)
    assert (result.added, result.missing) == (4, 4)
    fill(path, lambda row: 30 if row["design"] == "1" else 45)
    result = manual.record(path)
    assert (result.added, result.unchanged, result.missing) == (4, 4, 0)
    assert [r.id for r in manual.ranking()] == [2, 1]
    second, new = manual.suggest()
    assert new and second != path and rows(second)[0]["design"] == "3"


@pytest.mark.parametrize("delimiter, decimal", [(";", ","), ("\t", ","), (",", ".")])
@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_reads_sheets_saved_by_excel(make, delimiter, decimal, encoding):
    lab = make(tester="manual", fabrics=["джинсы"], batch_size=1)
    path, _ = lab.suggest()
    fill(path, lambda row: 48.5, delimiter, encoding, decimal)
    lab.record(path)
    assert lab.ranking()[0].pulls == {"джинсы": [48.5, 48.5]}


def test_importing_twice_or_correcting_does_not_duplicate(manual):
    path, _ = manual.suggest()
    fill(path, lambda row: 30)
    manual.record(path)
    events = len(manual.journal.read())
    assert manual.record(path).unchanged == 8
    assert len(manual.journal.read()) == events
    fill(path, lambda row: 40 if (row["design"], row["repeat"]) == ("1", "2") else 30)
    result = manual.record(path)
    assert (result.added, result.corrected, result.unchanged) == (0, 2, 6)
    assert manual.ranking()[0].pulls == {"towel": [30, 40], "jeans": [30, 40]}


@pytest.mark.parametrize(
    "column, value, message",
    [
        ("held_force_n", "strong", "line 5.*strong"),
        ("held_force_n", "-3", "line 5"),
        ("held_force_n", "nan", "line 5"),
        ("design", "99", "line 5.*99"),
        ("fabric", "silk", "line 5.*silk"),
        ("repeat", "3", "line 5.*repeat"),
        ("repeat", "1", "line 5.*twice"),
    ],
)
def test_one_bad_row_imports_nothing(manual, column, value, message):
    path, _ = manual.suggest()
    fill(path, lambda row: 30)
    data = rows(path)
    data[3][column] = value
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, data[0].keys())
        writer.writeheader()
        writer.writerows(data)
    before = manual.journal.path.read_bytes()
    with pytest.raises(LabError, match=message):
        manual.record(path)
    assert manual.journal.path.read_bytes() == before


def test_record_explains_wrong_files(manual, tmp_path):
    manual.suggest()
    other = tmp_path / "other.csv"
    with pytest.raises(LabError, match="not found"):
        manual.record(other)
    other.write_text("a,b\n1,2\n")
    with pytest.raises(LabError, match="design"):
        manual.record(other)
    other.write_bytes("design,fabric,repeat,held_force_n\n1,джинсы,1,3\n".encode("cp1251"))
    with pytest.raises(LabError, match="UTF-8"):
        manual.record(other)


def test_failed_print_scores_zero_and_frees_the_batch(manual):
    path, _ = manual.suggest()
    fill(path, lambda row: 30 if row["design"] == "1" else None)
    manual.record(path)
    manual.fail(2, "teeth broke off")
    result = manual.ranking()[-1]
    assert (result.id, result.score.total, result.failed) == (2, 0.0, "teeth broke off")
    assert manual.suggest()[1] is True
    with pytest.raises(LabError, match="already"):
        manual.fail(2, "again")
    with pytest.raises(LabError, match="99"):
        manual.fail(99, "x")


# Changing the experiment


def test_edited_experiment_is_refused_until_explained(make):
    lab = make()
    lab.run(4)
    before = lab.journal.path.read_bytes()
    lab = edit(lab, lambda raw: raw["shape"]["parameters"].update(depth=[1, 2]))
    with pytest.raises(LabError, match="revise"):
        lab.run(8)
    assert lab.journal.path.read_bytes() == before
    lab.revise("shallow teeth slipped")
    lab.run(8)
    stages = [event for event in story(lab) if event["type"] == "stage_started"]
    assert [s["actor"] for s in stages] == ["human", "human"]
    assert stages[1]["note"] == "shallow teeth slipped"
    assert all(1 <= r.design["depth"] <= 2 for r in lab.ranking() if r.stage == 2)
    with pytest.raises(LabError, match="has not changed"):
        lab.revise("again")


def test_revise_needs_a_reason(make):
    lab = make()
    lab.run(4)
    lab = edit(lab, lambda raw: raw.update(batch_size=2))
    with pytest.raises(LabError, match="why"):
        lab.revise("  ")


def test_results_are_reused_only_where_they_still_apply(make):
    lab = make()
    lab.run(12)
    lab = edit(lab, lambda raw: raw["shape"]["parameters"].update(depth=[1, 2]))
    lab.revise("narrower")
    assert len(lab.learned()) == 12

    def waves(raw):
        raw["shape"]["template"] = "waves"
        del raw["shape"]["parameters"]["crest"]

    lab = edit(lab, waves)
    lab.revise("new shape")
    assert lab.learned() == []
    assert len(lab.ranking()) == 12  # Same fabrics and forces: still comparable.

    lab = edit(lab, lambda raw: raw["test"].update(target_force=80))
    lab.revise("pull harder")
    assert lab.ranking() == []


def test_simulated_and_measured_results_never_mix(make):
    lab = make()
    lab.run(4)
    with pytest.raises(LabError, match="simulator"):
        lab.suggest()
    with pytest.raises(LabError, match="simulator"):
        lab.record(lab.folder / "x.csv")
    lab = edit(lab, lambda raw: raw.update(tester="manual"))
    lab.revise("real prints now")
    assert lab.ranking() == [] and lab.learned() == []
    with pytest.raises(LabError, match="manual"):
        lab.run(8)


def test_late_results_of_an_earlier_stage_are_kept(manual):
    path, _ = manual.suggest()
    lab = edit(manual, lambda raw: raw["shape"]["parameters"].update(depth=[1, 2]))
    lab.revise("narrower")
    newer, new = lab.suggest()
    assert new and newer != path
    fill(path, lambda row: 30)
    lab.record(path)
    assert {r.id for r in lab.ranking()} == {1, 2}


def test_journal_is_plain_json(make):
    lab = make()
    lab.run(4)
    for line in lab.journal.path.read_text(encoding="utf-8").splitlines():
        assert json.loads(line)["type"] in {"stage_started", "batch_proposed", "pulls_recorded"}


# Found in review


def test_decimal_comma_in_a_comma_sheet_is_refused_not_truncated(manual):
    path, _ = manual.suggest()
    text = path.read_text(encoding="utf-8-sig")
    path.write_text(text.replace("1,towel,1,", "1,towel,1,48,5", 1), encoding="utf-8")
    with pytest.raises(LabError, match="line 2.*48.5"):
        manual.record(path)


def test_sheet_with_everything_in_one_column_is_explained(manual):
    path, _ = manual.suggest()
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    path.write_text("\n".join(line + ";" for line in lines), encoding="utf-8")
    with pytest.raises(LabError, match="one column"):
        manual.record(path)


def test_sheet_uses_semicolons_where_the_comma_is_a_decimal_mark(manual, monkeypatch):
    monkeypatch.setattr(lab_module, "_decimal_comma", lambda: True)
    path, _ = manual.suggest()
    text = path.read_text(encoding="utf-8-sig")
    assert text.startswith("design;fabric;repeat;held_force_n")
    path.write_text(text.replace("1;towel;1;", "1;towel;1;48,5", 1), encoding="utf-8")
    assert manual.record(path).added == 1
    assert manual.tested[1].pulls == {("towel", 1): 48.5}


def test_pulls_of_a_broken_design_do_not_block_the_sheet(manual):
    path, _ = manual.suggest()
    fill(path, lambda row: 30)
    manual.fail(2, "teeth broke")
    assert manual.record(path).added == 8
    assert {r.id: r.score.total for r in manual.ranking()} == {1: 0.6, 2: 0.0}


def test_failure_can_be_withdrawn(manual):
    path, _ = manual.suggest()
    fill(path, lambda row: 30)
    manual.record(path)
    manual.fail(2, "wrong number")
    manual.unfail(2)
    again = Lab(manual.folder)
    assert [r.failed for r in again.ranking()] == [None, None]
    with pytest.raises(LabError, match="not marked"):
        again.unfail(2)


def test_unfinished_designs_of_earlier_stages_are_not_forgotten(manual, monkeypatch):
    manual.suggest()
    lab = edit(manual, lambda raw: raw.update(batch_size=3))
    lab.revise("bigger batches")
    assert [t.id for t in lab.left_behind()] == [1, 2]
    seen = {}

    def spy(config, observed, pending, count, rng):
        seen["pending"] = pending
        return propose(config, observed, pending, count, rng)

    propose = lab_module.propose
    monkeypatch.setattr(lab_module, "propose", spy)
    lab.suggest()
    assert seen["pending"] == [lab.tested[1].design, lab.tested[2].design]


def test_journal_with_a_missing_line_is_reported(manual):
    path, _ = manual.suggest()
    fill(path, lambda row: 30)
    manual.record(path)
    lines = manual.journal.path.read_bytes().splitlines(keepends=True)
    manual.journal.path.write_bytes(lines[0] + lines[2])
    with pytest.raises(JournalError, match="line is missing"):
        Lab(manual.folder)


def test_old_sheet_is_not_attached_to_new_designs(manual):
    path, _ = manual.suggest()
    fill(path, lambda row: 30)
    manual.journal.path.unlink()
    with pytest.raises(LabError, match="batch-001.csv"):
        Lab(manual.folder).suggest()
    assert not manual.journal.path.exists()


def test_cleared_cells_are_pointed_out(manual):
    path, _ = manual.suggest()
    fill(path, lambda row: 30)
    manual.record(path)
    fill(path, lambda row: None if row["design"] == "1" else 30)
    assert manual.record(path).cleared == 4
