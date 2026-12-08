"""Append-only JSONL storage so expensive generations are never lost.

Every record is flushed and fsynced as soon as it is written. If a stage crashes,
rerun it: completed questions are skipped (resume).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable, Iterator


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:  # a half-written last line after a crash
                raise ValueError(f"{path}:{line_no}: invalid JSON ({e})") from e
    return records


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


class JsonlStore:
    """Append-only store keyed by `key_field` (latest record per key wins)."""

    def __init__(self, path: str | Path, key_field: str = "question_id"):
        self.path = Path(path)
        self.key_field = key_field
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: dict[str, Any]) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def latest(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for r in read_jsonl(self.path):
            out[r[self.key_field]] = r
        return out

    def completed_ids(self, ok_status: tuple[str, ...] = ("ok",)) -> set[str]:
        return {k for k, r in self.latest().items() if r.get("status") in ok_status}

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self.latest().values())
