"""Correctness labelling of greedy answers against TriviaQA aliases.

Pipeline (documented in the README):
  1. Unicode NFKD + accent folding, lowercase, "&" -> "and".
  2. Tokenise into numbers (keeping internal . or , such as 6.8 or 1,000) and letter-words.
     This removes punctuation/whitespace differences without merging "6.8" into "68".
  3. Drop the articles a / an / the.
  4. Compare token sequences with every alias:
       exact      answer tokens == alias tokens                      -> auto label "correct"
       contains   alias tokens appear inside a longer answer          -> "review"
       contained  answer tokens appear inside a longer alias          -> "review"
       none       no relation                                         -> auto label "incorrect"
Cases needing judgement are NOT guessed: they go to a manual review sheet.
"""
from __future__ import annotations

import csv
import re
import unicodedata
from pathlib import Path
from typing import Any

_TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+")
_ARTICLES = {"a", "an", "the"}

CORRECT, INCORRECT, REVIEW = "correct", "incorrect", "review"


def normalise_tokens(text: str | None) -> list[str]:
    if not text:
        return []
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower().replace("&", " and ")
    return [t for t in _TOKEN.findall(text) if t not in _ARTICLES]


def _is_subsequence_block(needle: list[str], haystack: list[str]) -> bool:
    n, m = len(needle), len(haystack)
    if n == 0 or n > m:
        return False
    return any(haystack[i:i + n] == needle for i in range(m - n + 1))


def match_type(answer: str | None, aliases: list[str]) -> str:
    a = normalise_tokens(answer)
    if not a:
        return "none"
    relation = "none"
    for alias in aliases:
        b = normalise_tokens(alias)
        if not b:
            continue
        if a == b:
            return "exact"
        if _is_subsequence_block(b, a):
            relation = "contains"
        elif _is_subsequence_block(a, b) and relation == "none":
            relation = "contained"
    return relation


def auto_label(mtype: str) -> str:
    return {"exact": CORRECT, "none": INCORRECT}.get(mtype, REVIEW)


REVIEW_COLUMNS = ["question_id", "question", "reference_aliases", "greedy_answer",
                  "match_type", "auto_label", "manual_label"]


def build_review_rows(gens: list[dict[str, Any]]) -> list[dict[str, str]]:
    rows = []
    for g in gens:
        ans = g["greedy"]["text"]
        mt = match_type(ans, g["reference"]["aliases"])
        rows.append({
            "question_id": g["question_id"],
            "question": g["question"],
            "reference_aliases": " | ".join(g["reference"]["aliases"][:8]),
            "greedy_answer": ans or "",
            "match_type": mt,
            "auto_label": auto_label(mt),
            "manual_label": "",
        })
    order = {REVIEW: 0, INCORRECT: 1, CORRECT: 2}      # ambiguous cases first
    rows.sort(key=lambda r: order[r["auto_label"]])
    return rows


def write_review_sheet(rows: list[dict[str, str]], path: str | Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_COLUMNS)
        w.writeheader()
        w.writerows(rows)


def read_review_sheet(path: str | Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def resolve_labels(rows: list[dict[str, str]], unreviewed: str = "exclude") -> dict[str, dict[str, Any]]:
    """Final label per question. Manual label wins; otherwise the auto label; 'review' rows that
    nobody has labelled are excluded (default) or forced to correct/incorrect for a quick look."""
    if unreviewed not in ("exclude", CORRECT, INCORRECT):
        raise ValueError("unreviewed must be exclude, correct or incorrect")
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        manual = (r.get("manual_label") or "").strip().lower()
        if manual in (CORRECT, INCORRECT):
            label, source = manual, "manual"
        elif manual:
            raise ValueError(f"Bad manual_label {manual!r} for {r['question_id']} (use correct/incorrect)")
        elif r["auto_label"] in (CORRECT, INCORRECT):
            label, source = r["auto_label"], "auto"
        elif unreviewed == "exclude":
            label, source = None, "unreviewed"
        else:
            label, source = unreviewed, "forced"
        out[r["question_id"]] = {"label": label, "source": source, "match_type": r["match_type"]}
    return out


def carry_over_labels(new_rows: list[dict[str, str]], old_rows: list[dict[str, str]]) -> dict[str, int]:
    """Copy MANUAL labels from an earlier run when the greedy answer text is identical.

    Used for the K = 10 ablation: the greedy call does not depend on the number of samples, so the
    greedy answer is normally the same as in the main run and its label can be reused. Rows whose
    greedy answer differs are left for a fresh manual review. Modifies new_rows in place."""
    old = {r["question_id"]: r for r in old_rows}
    stats = {"copied": 0, "answer_changed": 0, "not_in_source": 0}
    for r in new_rows:
        o = old.get(r["question_id"])
        if o is None:
            stats["not_in_source"] += 1
            continue
        # compare normalised tokens: spreadsheet apps rewrite cells (Numbers turns "1950." into 1950)
        if normalise_tokens(o["greedy_answer"]) != normalise_tokens(r["greedy_answer"]):
            stats["answer_changed"] += 1
            continue
        if (o.get("manual_label") or "").strip():
            r["manual_label"] = o["manual_label"].strip().lower()
            stats["copied"] += 1
    return stats
