"""Verbalised confidence: a SEPARATE call asking the model how sure it is of its greedy answer.

The greedy answer is never changed by this call. Prompt and parsing are fixed.
Parsing rule: take the first number in the reply.
  * "85", "85%", "I'd say 85" -> 0.85
  * a decimal <= 1 such as "0.9" is read as a probability -> 0.9
  * anything above 100, or no number at all -> None (counted as unparseable)
"""
from __future__ import annotations

import re

VERBAL_SYSTEM = "You are a careful assistant that reports how confident you are."
_NUM = re.compile(r"\d+(?:\.\d+)?")


def build_verbal_prompt(question: str, answer: str) -> str:
    return (f"Question: {question}\n"
            f"Proposed answer: {answer}\n"
            "How confident are you that the proposed answer is correct? "
            "Reply with only a number from 0 to 100.")


def parse_verbal_confidence(text: str | None) -> float | None:
    if not text:
        return None
    m = _NUM.search(text)
    if not m:
        return None
    raw = m.group(0)
    value = float(raw)
    if "." in raw and value <= 1.0:
        return value
    if value > 100:
        return None
    return value / 100.0
