import pytest

from src.utils.persistence import JsonlStore, read_jsonl, write_jsonl


def test_append_and_latest_wins(tmp_path):
    store = JsonlStore(tmp_path / "g.jsonl")
    store.append({"question_id": "q1", "status": "partial", "v": 1})
    store.append({"question_id": "q2", "status": "ok", "v": 2})
    store.append({"question_id": "q1", "status": "ok", "v": 3})      # retry succeeded
    latest = store.latest()
    assert latest["q1"]["v"] == 3
    assert store.completed_ids() == {"q1", "q2"}


def test_partial_not_counted_as_completed(tmp_path):
    store = JsonlStore(tmp_path / "g.jsonl")
    store.append({"question_id": "q1", "status": "partial"})
    assert store.completed_ids() == set()


def test_unicode_roundtrip(tmp_path):
    p = tmp_path / "u.jsonl"
    write_jsonl(p, [{"question_id": "q", "text": "Zoë Kravitz – Beyoncé"}])
    assert read_jsonl(p)[0]["text"] == "Zoë Kravitz – Beyoncé"


def test_corrupt_line_raises(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text('{"a": 1}\n{"b": \n')
    with pytest.raises(ValueError):
        read_jsonl(p)


def test_missing_file_is_empty(tmp_path):
    assert read_jsonl(tmp_path / "nope.jsonl") == []
