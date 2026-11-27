"""LanguageAdapter protocol and shared multi-stack models."""

from enum import StrEnum
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel

from refit.indexing.graph import DependencyEdge
from refit.models import CodeChunk, Finding, Patch


class StackKind(StrEnum):
    """Supported target repository technology stacks."""

    PYTHON = "python"
    JS_TS = "js_ts"
    RUST = "rust"


class SandboxSpec(BaseModel):
    """Container image and verification commands for a language stack."""

    image: str
    dockerfile: str
    test_command: list[str]
    lint_command: list[str] | None = None
    typecheck_command: list[str] | None = None


class LanguageAdapter(Protocol):
    """Modular per-stack adapter keeping agents/, rag/, and verification/ language-agnostic."""

    stack: StackKind

    def detect(self, repo_path: Path) -> bool:
        """Return True if this stack is present in repo_path."""
        ...

    def excluded_dirs(self) -> frozenset[str]:
        """Return directory names to skip during file discovery."""
        ...

    def iter_source_files(self, repo_path: Path) -> list[Path]:
        """Return sorted relative paths to safe source files for this stack."""
        ...

    def extract_chunks(self, rel_path: Path, source_bytes: bytes) -> list[CodeChunk]:
        """Extract syntax-aware CodeChunks from a single source file."""
        ...

    def extract_dependencies(
        self,
        rel_path: Path,
        source_bytes: bytes,
    ) -> tuple[list[str], list[DependencyEdge]]:
        """Extract module/symbol nodes and dependency edges from a single source file."""
        ...

    def analyze_static(self, repo_path: Path) -> list[Finding]:
        """Run static analysis without executing target-repository code."""
        ...

    def apply_codemods(self, repo_path: Path, rel_path: Path, task_id: str) -> Patch | None:
        """Apply deterministic codemods if applicable, returning a Patch or None."""
        ...

    def sandbox_spec(self) -> SandboxSpec:
        """Return the Docker sandbox image and test/lint commands for this stack."""
        ...

    def parse_check(self, repo_dir: Path, rel_paths: list[Path]) -> bool:
        """Verify modified files parse cleanly without executing target code."""
        ...
