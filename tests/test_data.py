import pytest

from shop_tools import data
from shop_tools.data import clean_test, load, load_set, near_copies, save, split
from shop_tools.report import table


def row(text, expected="track_order", kind=""):
    return {"text": text, "expected": expected, "kind": kind}


def test_near_copies_ignore_case_and_punctuation():
    new = [row("Where is my ORDER??"), row("I want to cancel the lamp")]
    old = [row("where is my order"), row("these shoes pinch")]
    assert near_copies(new, old) == [(0, 0)]


def test_split_keeps_the_mix_and_loses_nothing():
    rows = [row(f"message {i}", a) for a in ("track_order", "return_item") for i in range(50)]
    train, practice = split(rows)
    assert (len(train), len(practice)) == (80, 20)
    assert sum(r["expected"] == "track_order" for r in practice) == 10
    assert sorted(map(str, train + practice)) == sorted(map(str, rows))


def test_load_rejects_unknown_action(tmp_path):
    save(tmp_path / "x.jsonl", [row("hello", "refund")])
    with pytest.raises(ValueError):
        load(tmp_path / "x.jsonl")


def test_clean_test_numbers_messages_and_leaves_out_copies_and_repeats():
    new = [row("where is my order"), row("send a bigger lamp"), row("Send a bigger lamp!")]
    kept, copies, repeats = clean_test(new, [row("Where is my order?")])
    assert [r["id"] for r in kept] == ["t0002"]
    assert (copies, repeats) == (["t0001"], ["t0003"])


@pytest.fixture
def files(tmp_path, monkeypatch):
    (tmp_path / "raw").mkdir()
    monkeypatch.setattr(data, "DATA", tmp_path)
    monkeypatch.setattr(data, "GENERATED", tmp_path / "raw" / "generated.jsonl")
    monkeypatch.setattr(data, "NEW_TEST", tmp_path / "raw" / "new_test.jsonl")
    save(data.GENERATED, [row("where is my order")])
    return tmp_path


def test_new_messages_without_ids_reach_the_table(files):
    save(data.NEW_TEST, [{"text": "stop the sofa please", "expected": "cancel_order"},
                         {"text": "Where is my order?", "expected": "track_order"}])
    data.prepare_test()
    answered = [{**r, "chosen": "cancel_order", "prompt": "p"} for r in load_set("test")]
    assert "1/1 = 100.0%" in table({"original": answered})


@pytest.mark.parametrize("bad", [
    {"text": "stop the sofa please", "expected": "cancel_order"},
    {"id": "t0001", "text": "Where is my order?", "expected": "track_order"},
])
def test_unprepared_test_is_refused(files, bad):
    save(files / "test.jsonl", [bad])
    with pytest.raises(ValueError, match="not prepared"):
        load_set("test")
