"""Stage A: stochastic + greedy generation, persisted per question."""
from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Protocol

from src.config import config_fingerprint
from src.inference.ollama_client import OllamaError
from src.utils.logging import get_logger
from src.utils.persistence import JsonlStore

SCHEMA_VERSION = "1.0"
log = get_logger()


class ChatClient(Protocol):
    model: str

    def chat(self, system: str, user: str, options: dict[str, Any]) -> dict[str, Any]: ...


def sample_seed(base_seed: int, q_index: int, i: int) -> int:
    """Deterministic, distinct seed per (question, sample). i = 999 is the greedy answer."""
    return base_seed + 1000 * q_index + i


def _one_call(client: ChatClient, system: str, question: str, options: dict[str, Any]) -> dict[str, Any]:
    t0 = time.time()
    try:
        out = client.chat(system, question, options)
        return {
            "text": out["text"],
            "seed": options["seed"],
            "error": None,
            "eval_count": out.get("eval_count"),
            "seconds": round(time.time() - t0, 3),
        }
    except OllamaError as e:
        return {"text": None, "seed": options["seed"], "error": str(e), "eval_count": None,
                "seconds": round(time.time() - t0, 3)}


def generate_record(client: ChatClient, q: dict[str, Any], q_index: int, cfg: dict[str, Any]) -> dict[str, Any]:
    inf = cfg["inference"]
    base_seed = cfg["run"]["seed"]
    system = inf["system_prompt"]

    samples = []
    for i in range(inf["n_samples"]):
        options = {
            "temperature": inf["sample_temperature"],
            "top_p": inf["top_p"],
            "top_k": inf["top_k"],
            "num_predict": inf["num_predict"],
            "seed": sample_seed(base_seed, q_index, i),
        }
        samples.append(_one_call(client, system, q["question"], options))

    greedy_options = {
        "temperature": inf["greedy_temperature"],
        "num_predict": inf["num_predict"],
        "seed": sample_seed(base_seed, q_index, 999),
    }
    greedy = _one_call(client, system, q["question"], greedy_options)

    n_ok = sum(1 for s in samples if s["error"] is None and s["text"])
    status = "ok" if (greedy["error"] is None and greedy["text"] and n_ok == inf["n_samples"]) else "partial"
    return {
        "schema_version": SCHEMA_VERSION,
        "question_id": q["question_id"],
        "q_index": q_index,
        "question": q["question"],
        "reference": q["reference"],
        "model": client.model,
        "config_fingerprint": config_fingerprint(cfg),
        "inference_config": {k: inf[k] for k in (
            "n_samples", "sample_temperature", "top_p", "top_k", "num_predict",
            "greedy_temperature", "system_prompt")},
        "stochastic": samples,
        "greedy": greedy,
        "status": status,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def run_generation(client: ChatClient, questions: list[dict[str, Any]], store: JsonlStore,
                   cfg: dict[str, Any]) -> dict[str, int]:
    """Generate for every question not yet completed. Safe to rerun (resumes)."""
    done = store.completed_ids()
    todo = [(i, q) for i, q in enumerate(questions) if q["question_id"] not in done]
    log.info("generation: %d questions total, %d already done, %d to do", len(questions), len(done), len(todo))
    t_start = time.time()
    counts = {"ok": 0, "partial": 0}
    for n, (q_index, q) in enumerate(todo, 1):
        rec = generate_record(client, q, q_index, cfg)
        store.append(rec)
        counts[rec["status"]] += 1
        elapsed = time.time() - t_start
        log.info("[%d/%d] %s | %s | greedy=%r | %.1fs/question",
                 n, len(todo), q["question_id"], rec["status"], (rec["greedy"]["text"] or "")[:50],
                 elapsed / n)
    return counts
