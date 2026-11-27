"""Offline RAG recall@5 evaluation runner."""

import json
import tempfile
from pathlib import Path

from refit.rag import DocInput, HashingEmbedder, RagStore, hybrid_retrieve, ingest_docs

DATASET_PATH = Path(__file__).resolve().parent / "datasets" / "rag_queries.json"


def evaluate_rag(
    dataset_path: Path = DATASET_PATH,
    top_k: int = 5,
    limit: int | None = None,
) -> tuple[float, int, int]:
    """Run labeled RAG queries and return (recall_at_k, hits, total_queries)."""
    payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    docs = [DocInput.model_validate(item) for item in payload["docs"]]
    queries = payload["queries"][:limit] if limit is not None else payload["queries"]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        store = RagStore(persist_dir=Path(tmpdir) / "chroma", embedder=HashingEmbedder())
        try:
            ingest_docs(store, docs)

            hits = 0
            for entry in queries:
                results = hybrid_retrieve(
                    store,
                    entry["query"],
                    collection=RagStore.DOCS_COLLECTION,
                    target_version=entry["version"],
                    top_k=top_k,
                )
                locators = {ev.locator for ev in results}
                if entry["expected_locator"] in locators:
                    hits += 1
        finally:
            store.close()

    total = len(queries)
    recall = hits / total if total else 0.0
    return recall, hits, total


if __name__ == "__main__":
    recall_at_5, hit_count, total_count = evaluate_rag()
    print(f"RAG recall@5: {recall_at_5:.4f} ({hit_count}/{total_count})")
