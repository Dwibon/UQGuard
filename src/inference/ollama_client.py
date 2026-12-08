"""Thin client for a local Ollama server (HTTP API)."""
from __future__ import annotations

import time
from typing import Any

import requests


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, base_url: str, model: str, timeout_s: float = 120.0, retries: int = 2):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.retries = retries
        self.session = requests.Session()

    # -- low level -----------------------------------------------------------------
    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        last_err: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                resp = self.session.request(
                    method, f"{self.base_url}{path}", json=payload, timeout=self.timeout_s
                )
                if resp.status_code != 200:
                    raise OllamaError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                return resp.json()
            except (requests.RequestException, OllamaError, ValueError) as e:
                last_err = e
                time.sleep(min(2 ** attempt, 8))
        raise OllamaError(f"{method} {path} failed after {self.retries + 1} attempts: {last_err}")

    # -- public API ----------------------------------------------------------------
    def chat(self, system: str, user: str, options: dict[str, Any], logprobs: bool = False) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": options,
        }
        if logprobs:
            payload["logprobs"] = True
        data = self._request("POST", "/api/chat", payload)
        text = (data.get("message") or {}).get("content", "")
        out = {
            "text": text.strip(),
            "eval_count": data.get("eval_count"),
            "total_duration_ns": data.get("total_duration"),
        }
        if logprobs:
            # Observed format: top-level list of {"token", "logprob", "bytes"}, one per generated token.
            lp = data.get("logprobs")
            out["token_logprobs"] = (
                [float(t["logprob"]) for t in lp if "logprob" in t] if isinstance(lp, list) else None
            )
        return out

    def list_models(self) -> list[str]:
        data = self._request("GET", "/api/tags")
        return [m.get("name", "") for m in data.get("models", [])]

    def unload(self) -> None:
        """Ask Ollama to free the model from memory (keep_alive = 0)."""
        try:
            self._request("POST", "/api/generate", {"model": self.model, "keep_alive": 0})
        except OllamaError:
            pass  # best effort

    def probe_logprobs(self) -> dict[str, Any]:
        """Test whether this server/version returns token log-probabilities.

        Returns a report; it does NOT assume the answer. Used for the optional baseline.
        """
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": "Say the single word: Paris"}],
            "stream": False,
            "logprobs": True,
            "options": {"temperature": 0, "num_predict": 4},
        }
        try:
            data = self._request("POST", "/api/chat", payload)
        except OllamaError as e:
            return {"supported": False, "reason": str(e)}
        found = "logprobs" in data or "logprobs" in (data.get("message") or {})
        return {"supported": bool(found), "response_keys": sorted(data.keys())}
