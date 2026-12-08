"""Sanity-check the local Ollama setup (connectivity, model, speed, log-prob support).

Usage: python -m scripts.check_ollama [--config configs/experiment.yaml]
"""
from __future__ import annotations

import argparse
import time

from src.config import load_config
from src.inference.ollama_client import OllamaClient, OllamaError


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    args = ap.parse_args()
    inf = load_config(args.config)["inference"]
    client = OllamaClient(inf["base_url"], inf["model"], inf["timeout_s"], retries=0)

    try:
        models = client.list_models()
    except OllamaError as e:
        raise SystemExit(f"Cannot reach Ollama at {inf['base_url']}: {e}\n"
                         "Start the Ollama app (or `ollama serve`) and retry.")
    print("Installed models:", ", ".join(models) or "(none)")
    if inf["model"] not in models:
        raise SystemExit(f"Model '{inf['model']}' not installed. Run: ollama pull {inf['model']}")

    t0 = time.time()
    out = client.chat(inf["system_prompt"], "What is the capital of France?",
                      {"temperature": 0, "num_predict": inf["num_predict"], "seed": 1})
    print(f"Greedy test answer: {out['text']!r}  ({time.time() - t0:.1f}s incl. model load)")

    t0 = time.time()
    out2 = client.chat(inf["system_prompt"], "Who wrote Pride and Prejudice?",
                       {"temperature": 1.0, "top_p": inf["top_p"], "top_k": inf["top_k"],
                        "num_predict": inf["num_predict"], "seed": 2})
    print(f"Sampled test answer: {out2['text']!r}  ({time.time() - t0:.1f}s warm)")

    print("Log-prob probe:", client.probe_logprobs())
    print("(If 'supported' is False, the token log-probability baseline will be marked unavailable.)")
    client.unload()


if __name__ == "__main__":
    main()
