"""Hybrid retrieval (BM25 + vector + RRF), graph expansion, and citation checks."""

from refit.indexing.graph import DependencyGraph
from refit.models import Evidence
from refit.rag.rerank import Reranker
from refit.rag.store import RagStore


class CitationError(ValueError):
    """Raised when a patch cites evidence that was not retrieved."""


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    k: int = 60,
) -> list[tuple[str, float]]:
    """Combine multiple ranked ID lists using Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, item_id in enumerate(ranked, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + (1.0 / (k + rank))
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


def hybrid_retrieve(
    store: RagStore,
    query: str,
    *,
    collection: str = RagStore.DOCS_COLLECTION,
    target_version: str | None = None,
    top_k: int = 5,
    candidate_k: int = 20,
    reranker: Reranker | None = None,
) -> list[Evidence]:
    """Run version-filtered BM25 + vector search, fuse via RRF, and optionally rerank."""
    where = {"version": target_version} if target_version is not None else None
    bm25_ids = store.query_bm25(collection, query, n_results=candidate_k, where=where)
    vector_ids = store.query_vector(collection, query, n_results=candidate_k, where=where)

    fused = reciprocal_rank_fusion([bm25_ids, vector_ids])
    candidates: list[Evidence] = []
    limit = candidate_k if reranker is not None else top_k

    for item_id, score in fused[:limit]:
        item = store.get_item(collection, item_id)
        if item is None:
            continue
        candidates.append(
            Evidence(
                source=item.metadata.get("source", ""),
                version=item.metadata.get("version", ""),
                locator=item.metadata.get("locator", item_id),
                text=item.text,
                score=score,
            )
        )

    if reranker is not None:
        return reranker.rerank(query, candidates, top_n=top_k)
    return candidates[:top_k]


def expand_with_graph(graph: DependencyGraph, symbol: str) -> dict[str, list[str]]:
    """Return direct callers and callees for symbol from the static dependency graph."""
    return {
        "callers": graph.callers_of(symbol),
        "callees": graph.callees_of(symbol),
    }


def validate_citations(citations: list[str], retrieved: list[Evidence]) -> list[str]:
    """Validate that every citation matches a retrieved Evidence locator."""
    allowed = {ev.locator for ev in retrieved}
    invalid = [c for c in citations if c not in allowed]
    if invalid:
        raise CitationError(f"Unretrieved citations rejected: {invalid}")
    return citations
