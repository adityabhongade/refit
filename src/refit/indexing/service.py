"""Incremental repository indexing service."""

import hashlib
from pathlib import Path

from pydantic import BaseModel

from refit.config import get_settings
from refit.indexing.graph import DependencyGraph, build_dependency_graph, extract_file_dependencies
from refit.indexing.ignore import iter_python_files
from refit.indexing.parser import extract_chunks
from refit.indexing.store import FileIndexEntry, IndexStore
from refit.models import CodeChunk


class IndexStats(BaseModel):
    """Counters summarizing an indexing run."""

    files_total: int
    files_indexed: int
    files_skipped: int
    files_removed: int
    chunks_total: int
    edges_total: int


class IndexResult(BaseModel):
    """Output of indexing a repository."""

    repo_path: Path
    chunks: list[CodeChunk]
    graph: DependencyGraph
    stats: IndexStats


def index_repository(repo_path: Path, state_dir: Path | None = None) -> IndexResult:
    """Incrementally index Python files in repo_path and build its dependency graph."""
    resolved_repo = repo_path.resolve(strict=True)
    target_state_dir = state_dir or (resolved_repo / get_settings().state_dir_name)

    store = IndexStore()
    snapshot = store.load(target_state_dir)

    discovered = iter_python_files(resolved_repo)
    discovered_keys = {rel.as_posix() for rel in discovered}

    removed_keys = [key for key in snapshot.files if key not in discovered_keys]
    for key in removed_keys:
        del snapshot.files[key]

    files_indexed = 0
    files_skipped = 0

    for rel_path in discovered:
        key = rel_path.as_posix()
        source_bytes = (resolved_repo / rel_path).read_bytes()
        file_hash = hashlib.sha256(source_bytes).hexdigest()

        existing = snapshot.files.get(key)
        if existing is not None and existing.content_hash == file_hash:
            files_skipped += 1
            continue

        chunks = extract_chunks(rel_path, source_bytes)
        nodes, edges = extract_file_dependencies(rel_path, source_bytes)
        snapshot.files[key] = FileIndexEntry(
            content_hash=file_hash,
            chunks=chunks,
            nodes=nodes,
            edges=edges,
        )
        files_indexed += 1

    if files_indexed > 0 or removed_keys or not (target_state_dir / store.INDEX_FILENAME).exists():
        store.save(target_state_dir, snapshot)

    all_chunks: list[CodeChunk] = []
    file_entries = {}
    for key in sorted(snapshot.files):
        entry = snapshot.files[key]
        all_chunks.extend(entry.chunks)
        file_entries[key] = (entry.nodes, entry.edges)

    graph = build_dependency_graph(file_entries)
    stats = IndexStats(
        files_total=len(discovered),
        files_indexed=files_indexed,
        files_skipped=files_skipped,
        files_removed=len(removed_keys),
        chunks_total=len(all_chunks),
        edges_total=len(graph.edges),
    )
    return IndexResult(repo_path=resolved_repo, chunks=all_chunks, graph=graph, stats=stats)
