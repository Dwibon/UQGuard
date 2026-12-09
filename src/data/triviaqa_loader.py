"""TriviaQA subset loader.

Selection rule (fixed in advance, never based on model outputs):
  1. shuffle all validation indices with random.Random(seed)
  2. take the first `subset_size` questions
Stages are nested slices of this one list; each run uses the first n unique question texts.
"""
from __future__ import annotations

import random
import hashlib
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
    return build_subset_from_rows([ds[i] for i in range(len(ds))], n, seed)


def build_subset_from_rows(rows: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    """Shuffle source rows, merge repeated prompts, and preserve sampling indices.

    subset_index is the position in the shuffled source rows before duplicates
    are skipped. It preserves the old sampling seeds for unique questions.
    Aliases from repeated prompts are merged so no reference answer is lost.
    """
    normalised = [_normalise_row(row, i) for i, row in enumerate(rows)]
    aliases_by_question: dict[str, list[str]] = {}
    questions_by_id: dict[str, set[str]] = {}
    for rec in normalised:
        question = rec["question"]
        aliases = aliases_by_question.setdefault(question, [])
        for alias in rec["reference"]["aliases"]:
            if alias not in aliases:
                aliases.append(alias)
        questions_by_id.setdefault(rec["question_id"], set()).add(question)

    indices = list(range(len(normalised)))
    random.Random(seed).shuffle(indices)
    out: list[dict[str, Any]] = []
    seen_questions: set[str] = set()
    for shuffled_index, source_index in enumerate(indices):
        rec = normalised[source_index].copy()
        question = rec["question"]
        if question in seen_questions:
            continue
        seen_questions.add(question)
        raw_id = rec["question_id"]
        if len(questions_by_id[raw_id]) > 1:
            suffix = hashlib.sha1(question.encode("utf-8")).hexdigest()[:10]
            rec["question_id"] = f"{raw_id}__{suffix}"
        rec["reference"] = {
            "value": rec["reference"]["value"],
            "aliases": aliases_by_question[question],
        }
        rec["subset_index"] = shuffled_index
        out.append(rec)
        if len(out) >= n:
            break
    return out


def save_subset(records: list[dict[str, Any]], path: str | Path) -> None:
    write_jsonl(path, records)


def load_subset(path: str | Path, n: int | None = None) -> list[dict[str, Any]]:
    records = read_jsonl(path)
    if not records:
        raise FileNotFoundError(f"No subset found at {path}. Run: python -m scripts.prepare_data")
    return records if n is None else records[:n]
