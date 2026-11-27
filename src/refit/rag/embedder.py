"""Embedding interfaces and implementations (offline hashing + NVIDIA NIM)."""

import hashlib
import math
import re
from typing import Any, Protocol

import httpx

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


class Embedder(Protocol):
    """Protocol for text embedding providers."""

    model_name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document/passage texts for indexing."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query text."""
        ...


def _tokenize_for_hash(text: str) -> list[str]:
    base_tokens = _TOKEN_RE.findall(text.lower())
    tokens: list[str] = []
    for tok in base_tokens:
        tokens.append(tok)
        if "_" in tok:
            tokens.extend(part for part in tok.split("_") if len(part) >= 2)
    return tokens


class HashingEmbedder:
    """Deterministic offline feature-hashing embedder for unit tests and evals."""

    def __init__(self, dim: int = 256, model_name: str = "hashing-256") -> None:
        self.dim = dim
        self.model_name = model_name

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = _tokenize_for_hash(text)
        for idx, tok in enumerate(tokens):
            h = int.from_bytes(
                hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest(), "little"
            )
            bucket = h % self.dim
            sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
            vec[bucket] += sign
            if idx + 1 < len(tokens):
                bigram = f"{tok}__{tokens[idx + 1]}"
                bh = int.from_bytes(
                    hashlib.blake2b(bigram.encode("utf-8"), digest_size=8).digest(), "little"
                )
                vec[bh % self.dim] += 0.75 * (1.0 if ((bh >> 8) & 1) == 0 else -1.0)

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document texts deterministically."""
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        """Embed query text deterministically."""
        return self._embed_one(text)


class OpenAICompatibleEmbedder:
    """HTTP client for any OpenAI-compatible /v1/embeddings endpoint."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("Embedding API key must not be empty.")
        self.api_key = api_key
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._client = client

    def _request(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        payload: dict[str, Any] = {"model": self.model_name, "input": texts}
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        url = f"{self.base_url}/embeddings"
        if self._client is not None:
            response = self._client.post(url, json=payload, headers=headers)
        else:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                response = client.post(url, json=payload, headers=headers)
        response.raise_for_status()
        data = response.json().get("data")
        if not isinstance(data, list) or len(data) != len(texts):
            raise RuntimeError("Unexpected embedding response shape.")
        sorted_items = sorted(data, key=lambda item: int(item["index"]))
        return [[float(x) for x in item["embedding"]] for item in sorted_items]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document texts."""
        return self._request(texts)

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query."""
        return self._request([text])[0]


class NvidiaNimEmbedder:
    """HTTP client for NVIDIA NIM / OpenAI-compatible embedding endpoints."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "nvidia/nemotron-3.5-embed-8b",
        base_url: str = "https://integrate.api.nvidia.com/v1",
        timeout_seconds: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("NVIDIA NIM embedding API key must not be empty.")
        self.api_key = api_key
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._client = client

    def _request_embeddings(self, texts: list[str], input_type: str) -> list[list[float]]:
        if not texts:
            return []
        payload: dict[str, Any] = {
            "model": self.model_name,
            "input": texts,
            "input_type": input_type,
            "encoding_format": "float",
            "truncate": "END",
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        url = f"{self.base_url}/embeddings"

        if self._client is not None:
            response = self._client.post(url, json=payload, headers=headers)
        else:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                response = client.post(url, json=payload, headers=headers)

        response.raise_for_status()
        body = response.json()
        data = body.get("data")
        if not isinstance(data, list) or len(data) != len(texts):
            raise RuntimeError("Unexpected embedding response shape from NVIDIA NIM.")

        sorted_items = sorted(data, key=lambda item: int(item["index"]))
        return [[float(x) for x in item["embedding"]] for item in sorted_items]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed passage texts using input_type='passage'."""
        return self._request_embeddings(texts, input_type="passage")

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query using input_type='query'."""
        return self._request_embeddings([text], input_type="query")[0]
