"""Ingestion helpers for versioned documentation and syntax-aware code chunks."""

import hashlib
import re

from pydantic import BaseModel

from refit.models import CodeChunk
from refit.rag.store import RagItem, RagStore

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)


class DocInput(BaseModel):
    """Versioned documentation input for RAG ingestion."""

    source: str
    library: str
    version: str
    locator: str
    text: str


class IngestStats(BaseModel):
    """Counts of embedded vs skipped items during ingestion."""

    embedded: int
    skipped: int


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def chunk_markdown_doc(doc: DocInput) -> list[RagItem]:
    """Split a Markdown document by headings into RagItems with full metadata."""
    matches = list(_HEADING_RE.finditer(doc.text))
    sections: list[tuple[str, str]] = []

    if not matches:
        sections.append((doc.locator, doc.text.strip()))
    else:
        for idx, match in enumerate(matches):
            start = match.start()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(doc.text)
            heading_slug = re.sub(r"[^a-z0-9]+", "-", match.group(2).lower()).strip("-")
            sec_locator = f"{doc.locator}#{heading_slug}" if heading_slug else doc.locator
            body = doc.text[start:end].strip()
            if body:
                sections.append((sec_locator, body))

    items: list[RagItem] = []
    for idx, (sec_locator, body) in enumerate(sections):
        content_hash = _hash_text(body)
        item_id = f"{doc.library}@{doc.version}::{sec_locator}::{idx}"
        items.append(
            RagItem(
                id=item_id,
                text=body,
                content_hash=content_hash,
                metadata={
                    "kind": "doc",
                    "source": doc.source,
                    "library": doc.library,
                    "version": doc.version,
                    "locator": sec_locator,
                    "content_hash": content_hash,
                },
            )
        )
    return items


def ingest_docs(store: RagStore, docs: list[DocInput]) -> IngestStats:
    """Ingest versioned docs into the separate documentation collection."""
    items: list[RagItem] = []
    for doc in docs:
        items.extend(chunk_markdown_doc(doc))
    embedded, skipped = store.upsert(RagStore.DOCS_COLLECTION, items)
    return IngestStats(embedded=embedded, skipped=skipped)


def ingest_code_chunks(store: RagStore, chunks: list[CodeChunk]) -> IngestStats:
    """Ingest syntax-aware CodeChunks into the separate code collection."""
    items = [
        RagItem(
            id=chunk.id,
            text=f"{chunk.symbol}\n{chunk.text}",
            content_hash=chunk.content_hash,
            metadata={
                "kind": "code",
                "source": "target_repo",
                "library": "target_repo",
                "version": "HEAD",
                "locator": chunk.path.as_posix(),
                "symbol": chunk.symbol,
                "content_hash": chunk.content_hash,
            },
        )
        for chunk in chunks
    ]
    embedded, skipped = store.upsert(RagStore.CODE_COLLECTION, items)
    return IngestStats(embedded=embedded, skipped=skipped)
