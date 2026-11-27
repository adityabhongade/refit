"""Reranking interfaces and NVIDIA NIM NeMo Retriever reranker."""

from typing import Any, Protocol

import httpx

from refit.models import Evidence


class Reranker(Protocol):
    """Protocol for cross-encoder evidence rerankers."""

    def rerank(self, query: str, items: list[Evidence], top_n: int) -> list[Evidence]:
        """Reorder items by relevance to query and return the top_n results."""
        ...


class NoOpReranker:
    """Pass-through reranker for offline tests and baselines."""

    def rerank(self, query: str, items: list[Evidence], top_n: int) -> list[Evidence]:
        """Return the first top_n items unchanged."""
        _ = query
        return items[:top_n]


class NvidiaNimReranker:
    """HTTP client for NVIDIA NIM Nemotron reranking API."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "nvidia/nemotron-3.5-rerank-8b",
        rerank_url: str = (
            "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-8b/reranking"
        ),
        timeout_seconds: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("NVIDIA NIM rerank API key must not be empty.")
        self.api_key = api_key
        self.model_name = model_name
        self.rerank_url = rerank_url
        self.timeout_seconds = timeout_seconds
        self._client = client

    def rerank(self, query: str, items: list[Evidence], top_n: int) -> list[Evidence]:
        """Score and reorder candidate Evidence items via NVIDIA NIM rerank API."""
        if not items or top_n <= 0:
            return []

        payload: dict[str, Any] = {
            "model": self.model_name,
            "query": {"text": query},
            "passages": [{"text": item.text} for item in items],
            "truncate": "END",
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        if self._client is not None:
            response = self._client.post(self.rerank_url, json=payload, headers=headers)
        else:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                response = client.post(self.rerank_url, json=payload, headers=headers)

        response.raise_for_status()
        body = response.json()
        rankings = body.get("rankings")
        if not isinstance(rankings, list):
            raise RuntimeError("Unexpected rerank response shape from NVIDIA NIM.")

        sorted_rankings = sorted(rankings, key=lambda r: float(r["logit"]), reverse=True)
        reranked: list[Evidence] = []
        for entry in sorted_rankings[:top_n]:
            idx = int(entry["index"])
            if 0 <= idx < len(items):
                reranked.append(items[idx].model_copy(update={"score": float(entry["logit"])}))
        return reranked
