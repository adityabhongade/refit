"""Unit tests for RagStore collections, incremental embedding, and model-change rebuild."""

from pathlib import Path

from refit.models import CodeChunk
from refit.rag import DocInput, HashingEmbedder, RagStore, ingest_code_chunks, ingest_docs


class _CountingEmbedder(HashingEmbedder):
    def __init__(self, model_name: str = "counting-v1") -> None:
        super().__init__(model_name=model_name)
        self.doc_calls: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.doc_calls.append(texts)
        return super().embed_documents(texts)


def test_separate_collections_and_incremental_reembedding(tmp_path: Path) -> None:
    embedder = _CountingEmbedder("counting-v1")
    store = RagStore(persist_dir=tmp_path / "rag", embedder=embedder)

    docs = [
        DocInput(
            source="python-docs",
            library="python",
            version="3.13",
            locator="asyncio.md",
            text="# asyncio.run\nUse asyncio.run() instead of get_event_loop().",
        )
    ]
    chunks = [
        CodeChunk(
            id="c1",
            path=Path("app.py"),
            symbol="app.main",
            start_line=1,
            end_line=3,
            content_hash="h1",
            text="def main(): pass",
        )
    ]

    first_docs = ingest_docs(store, docs)
    first_code = ingest_code_chunks(store, chunks)
    assert first_docs.embedded == 1
    assert first_code.embedded == 1
    assert store.count(RagStore.DOCS_COLLECTION) == 1
    assert store.count(RagStore.CODE_COLLECTION) == 1

    embedder.doc_calls.clear()
    second_docs = ingest_docs(store, docs)
    second_code = ingest_code_chunks(store, chunks)
    assert second_docs.embedded == 0 and second_docs.skipped == 1
    assert second_code.embedded == 0 and second_code.skipped == 1
    assert embedder.doc_calls == []


def test_embedding_model_change_rebuilds_collections(tmp_path: Path) -> None:
    rag_dir = tmp_path / "rag"
    doc = DocInput(
        source="python-docs",
        library="python",
        version="3.13",
        locator="typing.md",
        text="# type statement\nUse type Alias = int.",
    )

    store_v1 = RagStore(persist_dir=rag_dir, embedder=_CountingEmbedder("embed-v1"))
    assert ingest_docs(store_v1, [doc]).embedded == 1
    assert store_v1.count(RagStore.DOCS_COLLECTION) == 1

    store_v2 = RagStore(persist_dir=rag_dir, embedder=_CountingEmbedder("embed-v2"))
    assert store_v2.count(RagStore.DOCS_COLLECTION) == 0
    assert ingest_docs(store_v2, [doc]).embedded == 1
