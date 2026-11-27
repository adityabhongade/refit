"""ChromaDB + BM25 persistent RAG store with separate code and docs collections."""

from pathlib import Path
from typing import Any

import chromadb
from pydantic import BaseModel, Field

from refit.rag.bm25 import BM25Document, BM25Index
from refit.rag.embedder import Embedder


class RagItem(BaseModel):
    """Normalized item stored in a RAG collection."""

    id: str
    text: str
    content_hash: str
    metadata: dict[str, str]


class _RagManifest(BaseModel):
    embedding_model: str = ""
    hashes: dict[str, dict[str, str]] = Field(default_factory=dict)


class RagStore:
    """Manages separate code and documentation collections in ChromaDB + BM25."""

    CODE_COLLECTION = "code_chunks"
    DOCS_COLLECTION = "docs_chunks"
    MANIFEST_FILENAME = "rag_manifest.json"

    def __init__(self, persist_dir: Path, embedder: Embedder) -> None:
        self.persist_dir = persist_dir
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._bm25: dict[str, BM25Index] = {
            self.CODE_COLLECTION: BM25Index(),
            self.DOCS_COLLECTION: BM25Index(),
        }
        self._records: dict[str, dict[str, RagItem]] = {
            self.CODE_COLLECTION: {},
            self.DOCS_COLLECTION: {},
        }
        self._manifest = self._load_or_reset_manifest()
        self._hydrate_existing()

    def _manifest_path(self) -> Path:
        return self.persist_dir / self.MANIFEST_FILENAME

    def _load_or_reset_manifest(self) -> _RagManifest:
        path = self._manifest_path()
        if not path.exists():
            manifest = _RagManifest(embedding_model=self.embedder.model_name)
            self._save_manifest(manifest)
            return manifest

        manifest = _RagManifest.model_validate_json(path.read_text(encoding="utf-8"))
        if manifest.embedding_model != self.embedder.model_name:
            existing_names = {col.name for col in self._client.list_collections()}
            for name in (self.CODE_COLLECTION, self.DOCS_COLLECTION):
                if name in existing_names:
                    self._client.delete_collection(name=name)
            manifest = _RagManifest(embedding_model=self.embedder.model_name)
            self._save_manifest(manifest)
        return manifest

    def _save_manifest(self, manifest: _RagManifest) -> None:
        tmp = self.persist_dir / f"{self.MANIFEST_FILENAME}.tmp"
        tmp.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(self._manifest_path())

    def _get_collection(self, name: str) -> Any:
        return self._client.get_or_create_collection(name=name)

    def _hydrate_existing(self) -> None:
        for name in (self.CODE_COLLECTION, self.DOCS_COLLECTION):
            col = self._get_collection(name)
            count = int(col.count())
            if count == 0:
                continue
            payload = col.get(include=["documents", "metadatas"])
            ids = payload.get("ids") or []
            docs = payload.get("documents") or []
            metas = payload.get("metadatas") or []
            bm25_docs: list[BM25Document] = []
            for item_id, text, meta in zip(ids, docs, metas, strict=False):
                if text is None:
                    continue
                str_meta = {str(k): str(v) for k, v in (meta or {}).items()}
                content_hash = str_meta.get("content_hash", "")
                self._records[name][item_id] = RagItem(
                    id=item_id,
                    text=text,
                    content_hash=content_hash,
                    metadata=str_meta,
                )
                bm25_docs.append(BM25Document(doc_id=item_id, text=text, metadata=str_meta))
            self._bm25[name].upsert(bm25_docs)

    def upsert(self, collection_name: str, items: list[RagItem]) -> tuple[int, int]:
        """Upsert items, embedding only new or changed content_hash entries.

        Returns (embedded_count, skipped_count).
        """
        col_hashes = self._manifest.hashes.setdefault(collection_name, {})
        to_embed: list[RagItem] = []
        skipped = 0

        for item in items:
            if col_hashes.get(item.id) == item.content_hash:
                skipped += 1
                continue
            to_embed.append(item)

        if not to_embed:
            return 0, skipped

        embeddings = self.embedder.embed_documents([item.text for item in to_embed])
        col = self._get_collection(collection_name)
        metadatas = [{**item.metadata, "content_hash": item.content_hash} for item in to_embed]
        col.upsert(
            ids=[item.id for item in to_embed],
            embeddings=embeddings,
            documents=[item.text for item in to_embed],
            metadatas=metadatas,
        )

        bm25_docs: list[BM25Document] = []
        for item, meta in zip(to_embed, metadatas, strict=True):
            col_hashes[item.id] = item.content_hash
            self._records[collection_name][item.id] = item
            bm25_docs.append(BM25Document(doc_id=item.id, text=item.text, metadata=meta))
        self._bm25[collection_name].upsert(bm25_docs)
        self._save_manifest(self._manifest)
        return len(to_embed), skipped

    def query_vector(
        self,
        collection_name: str,
        query: str,
        n_results: int = 10,
        where: dict[str, str] | None = None,
    ) -> list[str]:
        """Query ChromaDB vector collection with optional metadata filter."""
        col = self._get_collection(collection_name)
        total = int(col.count())
        if total == 0:
            return []

        query_vec = self.embedder.embed_query(query)
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_vec],
            "n_results": min(n_results, total),
        }
        if where:
            kwargs["where"] = where
        result = col.query(**kwargs)
        ids_nested = result.get("ids") or [[]]
        return [str(item_id) for item_id in ids_nested[0]]

    def query_bm25(
        self,
        collection_name: str,
        query: str,
        n_results: int = 10,
        where: dict[str, str] | None = None,
    ) -> list[str]:
        """Query the BM25 index with optional metadata pre-filtering."""
        hits = self._bm25[collection_name].search(query, top_k=n_results, where=where)
        return [doc_id for doc_id, _ in hits]

    def get_item(self, collection_name: str, item_id: str) -> RagItem | None:
        """Return a stored RagItem by ID."""
        return self._records[collection_name].get(item_id)

    def count(self, collection_name: str) -> int:
        """Return the number of items stored in collection_name."""
        return int(self._get_collection(collection_name).count())

    def close(self) -> None:
        """Release underlying ChromaDB resources (needed on Windows before temp cleanup)."""
        system = getattr(self._client, "_system", None)
        if system is not None and hasattr(system, "stop"):
            system.stop()
