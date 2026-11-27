"""LLM response cache keyed by provider, model, parameters, and prompt hash."""

import hashlib
import json
from pathlib import Path
from typing import Any


def make_cache_key(
    *,
    provider: str,
    model: str,
    params: dict[str, Any],
    prompt_text: str,
    schema_name: str,
) -> str:
    """Compute a deterministic SHA-256 cache key."""
    payload = json.dumps(
        {
            "provider": provider,
            "model": model,
            "params": params,
            "prompt_hash": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
            "schema": schema_name,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class LLMCache:
    """In-memory and optional JSON-file-backed cache for structured LLM responses."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        self.cache_dir = cache_dir
        self._mem: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        """Return cached raw JSON payload for key, or None."""
        if key in self._mem:
            return self._mem[key]
        if self.cache_dir is not None:
            path = self.cache_dir / f"{key}.json"
            if path.exists():
                raw = path.read_text(encoding="utf-8")
                self._mem[key] = raw
                return raw
        return None

    def set(self, key: str, raw_json: str) -> None:
        """Store raw JSON payload under key."""
        self._mem[key] = raw_json
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            path = self.cache_dir / f"{key}.json"
            path.write_text(raw_json, encoding="utf-8")
