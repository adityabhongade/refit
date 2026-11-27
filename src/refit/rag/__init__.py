"""RAG ingestion, hybrid retrieval, reranking, and citation validation."""

from refit.rag.bm25 import BM25Document, BM25Index
from refit.rag.embedder import (
    Embedder,
    HashingEmbedder,
    NvidiaNimEmbedder,
    OpenAICompatibleEmbedder,
)
from refit.rag.ingest import (
    DocInput,
    IngestStats,
    chunk_markdown_doc,
    ingest_code_chunks,
    ingest_docs,
)
from refit.rag.rerank import NoOpReranker, NvidiaNimReranker, Reranker
from refit.rag.retrieve import (
    CitationError,
    expand_with_graph,
    hybrid_retrieve,
    reciprocal_rank_fusion,
    validate_citations,
)
from refit.rag.store import RagItem, RagStore

__all__ = [
    "BM25Document",
    "BM25Index",
    "CitationError",
    "DocInput",
    "Embedder",
    "HashingEmbedder",
    "IngestStats",
    "NoOpReranker",
    "NvidiaNimEmbedder",
    "NvidiaNimReranker",
    "OpenAICompatibleEmbedder",
    "RagItem",
    "RagStore",
    "Reranker",
    "chunk_markdown_doc",
    "expand_with_graph",
    "hybrid_retrieve",
    "ingest_code_chunks",
    "ingest_docs",
    "reciprocal_rank_fusion",
    "validate_citations",
]
