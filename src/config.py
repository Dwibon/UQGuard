"""Configuration loading and fingerprinting."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def config_fingerprint(cfg: dict[str, Any], keys: tuple[str, ...] =
                       ("run", "data", "inference", "nli")) -> str:
    """Short hash of the settings that affect results, stored with every output."""
    subset = {k: cfg.get(k) for k in keys}
    blob = json.dumps(subset, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]
