"""TriviaQA subset loader.

Selection rule (fixed in advance, never based on model outputs):
  1. shuffle all validation indices with random.Random(seed)
  2. take the first `subset_size` questions
Stages are nested slices of this one list: the 10-question smoke test is the first 10
of the 30-question pilot, which is the first 30 of the 100-question main run.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from src.utils.persistence import read_jsonl, write_jsonl


def _normalise_row(row: dict[str, Any], source_index: int) -> dict[str, Any]:
    ans = row["answer"]
    value = ans.get("value", "")
    aliases = [value] + list(ans.get("aliases", []))
    aliases = list(dict.fromkeys(a for a in aliases if a))  # dedupe, keep order
    return {
        "question_id": str(row["question_id"]),
        "question": row["question"].strip(),
        "reference": {"value": value, "aliases": aliases},
        "source_index": source_index,
    }


def build_subset(
    n: int,
    seed: int,
    dataset: str = "mandarjoshi/trivia_qa",
    hf_config: str = "rc.nocontext",
    split: str = "validation",
) -> list[dict[str, Any]]:
    """Download TriviaQA (first run only) and return the fixed random subset."""
    from datasets import load_dataset  # imported lazily so tests do not need it

    ds = load_dataset(dataset, hf_config, split=split)
    indices = list(range(len(ds)))
    random.Random(seed).shuffle(indices)
    return [_normalise_row(ds[i], i) for i in indices[:n]]


def save_subset(records: list[dict[str, Any]], path: str | Path) -> None:
    write_jsonl(path, records)


def load_subset(path: str | Path, n: int | None = None) -> list[dict[str, Any]]:
    records = read_jsonl(path)
    if not records:
        raise FileNotFoundError(f"No subset found at {path}. Run: python -m scripts.prepare_data")
    return records if n is None else records[:n]
