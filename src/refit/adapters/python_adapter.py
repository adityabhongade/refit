"""Python LanguageAdapter wrapping v1 indexing, analysis, codemods, and sandbox."""

from pathlib import Path

from tree_sitter import Parser

from refit.adapters.base import SandboxSpec, StackKind
from refit.analysis.python_perf import analyze_python_perf
from refit.analysis.static import analyze_repository
from refit.indexing.graph import DependencyEdge, extract_file_dependencies
from refit.indexing.ignore import EXCLUDED_DIRS, iter_python_files
from refit.indexing.parser import PY_LANGUAGE, extract_chunks
from refit.models import CodeChunk, Finding, Patch
from refit.sandbox.docker import SANDBOX_DOCKERFILE
from refit.transforms import apply_codemods


class PythonAdapter:
    """LanguageAdapter implementation for Python 3.12+ repositories."""

    stack: StackKind = StackKind.PYTHON

    def __init__(self, *, include_ruff: bool = True, include_perf_rules: bool = True) -> None:
        self.include_ruff = include_ruff
        self.include_perf_rules = include_perf_rules

    def detect(self, repo_path: Path) -> bool:
        """Return True if repo_path contains Python manifests or .py files."""
        if (repo_path / "pyproject.toml").exists() or (repo_path / "setup.py").exists():
            return True
        return len(iter_python_files(repo_path)) > 0

    def excluded_dirs(self) -> frozenset[str]:
        """Return Python-specific excluded directories."""
        return EXCLUDED_DIRS

    def iter_source_files(self, repo_path: Path) -> list[Path]:
        """Return sorted relative paths to safe Python files."""
        return iter_python_files(repo_path)

    def extract_chunks(self, rel_path: Path, source_bytes: bytes) -> list[CodeChunk]:
        """Extract syntax-aware Python CodeChunks."""
        return extract_chunks(rel_path, source_bytes)

    def extract_dependencies(
        self,
        rel_path: Path,
        source_bytes: bytes,
    ) -> tuple[list[str], list[DependencyEdge]]:
        """Extract static Python import and call edges."""
        return extract_file_dependencies(rel_path, source_bytes)

    def analyze_static(self, repo_path: Path) -> list[Finding]:
        """Run static Python modernization, Ruff, and inference/backend perf checks."""
        findings = analyze_repository(repo_path, include_ruff=self.include_ruff)
        if self.include_perf_rules:
            findings.extend(analyze_python_perf(repo_path))
        findings.sort(key=lambda item: (item.path.as_posix(), item.span[0], item.kind, item.id))
        return findings

    def apply_codemods(self, repo_path: Path, rel_path: Path, task_id: str) -> Patch | None:
        """Apply deterministic LibCST codemods to rel_path."""
        return apply_codemods(repo_path, rel_path, task_id=task_id)

    def sandbox_spec(self) -> SandboxSpec:
        """Return the Python 3.12 Docker sandbox spec."""
        return SandboxSpec(
            image="refit-sandbox:py312",
            dockerfile=SANDBOX_DOCKERFILE,
            test_command=["python", "-m", "pytest", "-q"],
            lint_command=["ruff", "check", "."],
            typecheck_command=["mypy", "src"],
        )

    def parse_check(self, repo_dir: Path, rel_paths: list[Path]) -> bool:
        """Verify modified Python files parse cleanly with tree-sitter."""
        parser = Parser(PY_LANGUAGE)
        for rel_path in rel_paths:
            if rel_path.suffix != ".py":
                continue
            full = repo_dir / rel_path
            if full.exists() and parser.parse(full.read_bytes()).root_node.has_error:
                return False
        return True
