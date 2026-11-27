"""Incremental JSON persistence for the Phase 1 code index."""

from pathlib import Path

from pydantic import BaseModel, Field

from refit.indexing.graph import DependencyEdge
from refit.models import CodeChunk


class FileIndexEntry(BaseModel):
    """Cached parse and dependency data for a single source file."""

    content_hash: str
    chunks: list[CodeChunk] = Field(default_factory=list)
    nodes: list[str] = Field(default_factory=list)
    edges: list[DependencyEdge] = Field(default_factory=list)


class IndexSnapshot(BaseModel):
    """Serialized incremental index state."""

    version: int = 1
    files: dict[str, FileIndexEntry] = Field(default_factory=dict)


class IndexStore:
    """Reads and writes IndexSnapshot JSON atomically inside state_dir."""

    INDEX_FILENAME = "index.json"

    def load(self, state_dir: Path) -> IndexSnapshot:
        """Load an existing IndexSnapshot or return an empty one."""
        index_path = state_dir / self.INDEX_FILENAME
        if not index_path.exists():
            return IndexSnapshot()
        raw = index_path.read_text(encoding="utf-8")
        return IndexSnapshot.model_validate_json(raw)

    def save(self, state_dir: Path, snapshot: IndexSnapshot) -> Path:
        """Persist snapshot atomically and return the written file path."""
        state_dir.mkdir(parents=True, exist_ok=True)
        index_path = state_dir / self.INDEX_FILENAME
        tmp_path = state_dir / f"{self.INDEX_FILENAME}.tmp"
        tmp_path.write_text(snapshot.model_dump_json(indent=2), encoding="utf-8")
        tmp_path.replace(index_path)
        return index_path
