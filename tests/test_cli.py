import csv
import re

import pytest
import yaml

from margo_ai.cli import main


@pytest.fixture
def call(capsys):
    def run(*args, code=0):
        assert main([str(a) for a in args]) == code
        out, err = capsys.readouterr()
        return err if code else out

    return run


def edit(folder, change):
    path = folder / "experiment.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    change(raw)
    path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")


@pytest.mark.parametrize("template", ["ridges", "waves"])
def test_simulator_from_start_to_report(call, tmp_path, template):
    folder = tmp_path / "demo: 1"
    call("init", folder, "--template", template)
    assert "simulat" in call("run", folder, "--designs", 8).lower()
    assert "not real measurements" in call("status", folder)
    call("report", folder)
    html = (folder / "report.html").read_text(encoding="utf-8")
    assert "not real measurements" in html and "demo: 1" in html
    assert not re.search(r"""(src|href)=["']https?:""", html)


def test_manual_from_start_to_report(call, tmp_path):
    folder = tmp_path / "real"
    call("init", folder, "--tester", "manual")
    edit(folder, lambda raw: raw.update(fabrics=["<b>джинсы</b>", "towel"], batch_size=2))
    out = call("suggest", folder)
    sheet = folder / "sheets/batch-001.csv"
    assert str(sheet) in out
    with sheet.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        row["held_force_n"] = "10" if "джинсы" in row["fabric"] else "60"
    with sheet.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows[:-1])
    assert "1 pull still missing" in call("record", folder)
    call("fail", folder, 2, "cracked <script>")
    edit(folder, lambda raw: raw["shape"]["parameters"].update(depth=[1, 2]))
    assert "margo revise" in call("status", folder)
    call("revise", folder, "deeper teeth & fewer")
    call("report", folder)
    html = (folder / "report.html").read_text(encoding="utf-8")
    assert "not real measurements" not in html
    assert "<b>джинсы" not in html and "&lt;b&gt;джинсы" in html
    assert "<script>" not in html.split("</style>")[1].split("<script>\n")[0]
    assert "deeper teeth &amp; fewer" in html
    assert "[0.4, 3.0]" in html
    assert "0 of 3" in html and "3 of 3" in html  # Held pulls per fabric.


def test_mistakes_are_one_line_without_traceback(call, tmp_path):
    folder = tmp_path / "x"
    assert call("run", folder, code=2).count("\n") == 1
    call("init", folder)
    assert "already" in call("init", folder, code=2)
    assert "no results" in call("report", folder, code=2)
    edit(folder, lambda raw: raw.update(tester="robot"))
    assert "robot" in call("status", folder, code=2)


def test_empty_sheet_is_pointed_out(call, tmp_path):
    folder = tmp_path / "x"
    call("init", folder, "--tester", "manual")
    call("suggest", folder)
    assert "no filled rows" in call("record", folder)


def test_stopping_with_ctrl_c_is_calm(call, tmp_path, monkeypatch):
    folder = tmp_path / "x"
    call("init", folder)

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("margo_ai.lab.Lab.run", interrupted)
    assert "saved" in call("run", folder, code=130)


def test_printed_commands_can_be_pasted(call, tmp_path):
    folder = tmp_path / "мой захват"
    assert f"margo suggest '{folder}'" in call("init", folder, "--tester", "manual")
    out = call("suggest", folder)
    assert f"margo record '{folder}'" in out and f"margo fail '{folder}'" in out
    edit(folder, lambda raw: raw.update(batch_size=1))
    assert f"margo revise '{folder}'" in call("status", folder)


def fill(folder, batch, force):
    sheet = folder / f"sheets/batch-{batch:03d}.csv"
    with sheet.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        row["held_force_n"] = force(row)
    with sheet.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def bench(call, tmp_path):
    folder = tmp_path / "bench"
    call("init", folder, "--tester", "manual")
    edit(folder, lambda raw: raw.update(batch_size=1, fabrics=["towel", "denim"]))
    call("suggest", folder)
    return folder


def test_no_winner_is_announced_when_everything_broke(call, bench):
    call("fail", bench, 1, "snapped")
    assert "failed: snapped" in call("status", bench)
    call("report", bench)
    html = (bench / "report.html").read_text(encoding="utf-8")
    assert "No design has worked yet" in html and "snapped" in html
    assert "Best design" not in html and "0 of" not in html
    call("unfail", bench, 1)
    assert "Waiting for results of design 1" in call("status", bench)


def test_history_and_status_show_what_a_revision_did(call, bench):
    edit(bench, lambda raw: raw.update(fabrics=["towel", "silk"]))
    out = call("revise", bench, "silk matters more")
    assert "design 1" in out and "batch-001.csv" in out
    assert "batch-001.csv" in call("status", bench)
    call("suggest", bench)
    fill(bench, 2, lambda row: 30)
    call("record", bench)
    call("report", bench)
    html = (bench / "report.html").read_text(encoding="utf-8")
    assert "denim removed; silk added" in html


def test_changed_screw_holes_are_mentioned(call, bench):
    fill(bench, 1, lambda row: 30)
    call("record", bench)
    edit(bench, lambda raw: raw["mount"].update(hole_spacing=20))
    call("revise", bench, "new gripper")
    call("report", bench)
    assert "earlier screw holes" in (bench / "report.html").read_text(encoding="utf-8")


def test_fabric_bars_agree_with_the_weakest_label(call, bench):
    lucky = {"1": "150", "2": "5", "3": "5"}
    fill(bench, 1, lambda row: lucky[row["repeat"]] if row["fabric"] == "denim" else "40")
    call("record", bench)
    call("report", bench)
    html = (bench / "report.html").read_text(encoding="utf-8")
    values = re.findall(r'<text class="value"[^>]*>([\d.]+)</text>', html)
    assert values[:2] == ["0.80", "0.40"]
