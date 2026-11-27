"""Unit tests for hybrid retrieval, version filtering, NIM clients, graph, and citations."""

import json
from pathlib import Path

import httpx
import pytest

from refit.indexing.graph import DependencyEdge, DependencyGraph, EdgeKind
from refit.models import Evidence
from refit.rag import (
    CitationError,
    DocInput,
    HashingEmbedder,
    NvidiaNimEmbedder,
    NvidiaNimReranker,
    RagStore,
    expand_with_graph,
    hybrid_retrieve,
    ingest_docs,
    validate_citations,
)


def test_version_filtering_before_ranking(tmp_path: Path) -> None:
    store = RagStore(persist_dir=tmp_path / "rag", embedder=HashingEmbedder())
    ingest_docs(
        store,
        [
            DocInput(
                source="python-docs",
                library="python",
                version="3.11",
                locator="old.md",
                text="# old\nUse datetime.utcnow() in legacy code.",
            ),
            DocInput(
                source="python-docs",
                library="python",
                version="3.13",
                locator="new.md",
                text="# new\nUse datetime.now(datetime.UTC) instead of utcnow.",
            ),
        ],
    )

    results = hybrid_retrieve(
        store,
        "datetime utcnow replacement",
        target_version="3.13",
        top_k=5,
    )
    assert len(results) == 1
    assert results[0].version == "3.13"
    assert results[0].locator == "new.md#new"


def test_expand_with_graph_and_citation_validation() -> None:
    graph = DependencyGraph(
        nodes=["mod.caller", "mod.target", "mod.helper"],
        edges=[
            DependencyEdge(source="mod.caller", target="mod.target", kind=EdgeKind.CALLS),
            DependencyEdge(source="mod.target", target="mod.helper", kind=EdgeKind.CALLS),
        ],
    )
    context = expand_with_graph(graph, "mod.target")
    assert context == {"callers": ["mod.caller"], "callees": ["mod.helper"]}

    retrieved = [
        Evidence(
            source="python-docs",
            version="3.13",
            locator="library/datetime.md#utcnow",
            text="Use datetime.now(datetime.UTC).",
            score=0.9,
        )
    ]
    assert validate_citations(["library/datetime.md#utcnow"], retrieved) == [
        "library/datetime.md#utcnow"
    ]
    with pytest.raises(CitationError):
        validate_citations(["fabricated/doc.md"], retrieved)


def test_nvidia_nim_embedder_and_reranker_with_mock_transport() -> None:
    captured_embed_payloads: list[dict[str, object]] = []

    def embed_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_embed_payloads.append(body)
        inputs = body["input"]
        data = [{"index": idx, "embedding": [float(idx + 1), 0.5]} for idx in range(len(inputs))]
        return httpx.Response(200, json={"data": data})

    embed_client = httpx.Client(transport=httpx.MockTransport(embed_handler))
    embedder = NvidiaNimEmbedder(api_key="test-key", client=embed_client)
    doc_vecs = embedder.embed_documents(["doc one", "doc two"])
    q_vec = embedder.embed_query("search query")

    assert len(doc_vecs) == 2
    assert q_vec == [1.0, 0.5]
    assert captured_embed_payloads[0]["input_type"] == "passage"
    assert captured_embed_payloads[1]["input_type"] == "query"

    def rerank_handler(request: httpx.Request) -> httpx.Response:
        _ = request
        return httpx.Response(
            200,
            json={
                "rankings": [
                    {"index": 1, "logit": -0.2},
                    {"index": 0, "logit": -3.5},
                ]
            },
        )

    rerank_client = httpx.Client(transport=httpx.MockTransport(rerank_handler))
    reranker = NvidiaNimReranker(api_key="test-key", client=rerank_client)
    items = [
        Evidence(source="s", version="3.13", locator="a", text="first", score=0.5),
        Evidence(source="s", version="3.13", locator="b", text="second", score=0.4),
    ]
    reranked = reranker.rerank("query", items, top_n=2)
    assert [ev.locator for ev in reranked] == ["b", "a"]
    assert reranked[0].score == pytest.approx(-0.2)
