"""Unit test asserting Phase 2 RAG recall@5 acceptance threshold."""

from evals.rag_eval import evaluate_rag


def test_rag_recall_at_5_meets_threshold() -> None:
    recall_at_5, hits, total = evaluate_rag()
    assert total >= 30
    assert recall_at_5 >= 0.8, f"Expected recall@5 >= 0.8, got {recall_at_5:.4f} ({hits}/{total})"
