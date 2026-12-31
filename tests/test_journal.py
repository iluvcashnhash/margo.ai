import pytest

from margo_ai.journal import Journal, JournalError


@pytest.fixture
def journal(tmp_path):
    return Journal(tmp_path / "journal.jsonl")


def test_round_trip(journal):
    assert journal.read() == []
    journal.append("human", "note", text="джинсы")
    journal.append("program", "note", text="b")
    first, second = journal.read()
    assert (first["actor"], first["type"], first["text"]) == ("human", "note", "джинсы")
    assert first["time"] <= second["time"]


@pytest.mark.parametrize("torn", ['{"actor": "pro', '{"text": "джи'])
def test_line_torn_by_a_crash_is_dropped(journal, torn):
    journal.append("human", "note", text="a")
    with journal.path.open("ab") as file:
        file.write(torn.encode()[:-1])
    assert [event["text"] for event in journal.read()] == ["a"]
    journal.append("human", "note", text="b")
    assert [event["text"] for event in journal.read()] == ["a", "b"]


def test_complete_last_line_without_newline_is_kept(journal):
    journal.append("human", "note", text="a")
    journal.path.write_bytes(journal.path.read_bytes().rstrip(b"\n"))
    journal.append("human", "note", text="b")
    assert [event["text"] for event in journal.read()] == ["a", "b"]


@pytest.mark.parametrize("bad", ["garbage", "[1]", '{"actor": "human"}'])
def test_damage_in_the_middle_is_reported(journal, bad):
    journal.append("human", "note", text="a")
    with journal.path.open("a") as file:
        file.write(bad + "\n")
    journal.append("human", "note", text="b")
    with pytest.raises(JournalError, match="line 2"):
        journal.read()
