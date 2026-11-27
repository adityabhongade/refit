"""Codebase indexing: safe file discovery, syntax chunking, and dependency graph."""

from refit.indexing.graph import DependencyEdge, DependencyGraph, EdgeKind
from refit.indexing.ignore import iter_python_files
from refit.indexing.parser import extract_chunks
from refit.indexing.service import IndexResult, IndexStats, index_repository
from refit.indexing.store import IndexSnapshot, IndexStore

__all__ = [
    "DependencyEdge",
    "DependencyGraph",
    "EdgeKind",
    "IndexResult",
    "IndexSnapshot",
    "IndexStats",
    "IndexStore",
    "extract_chunks",
    "index_repository",
    "iter_python_files",
]
