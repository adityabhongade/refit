"""Rust LanguageAdapter using tree-sitter-rust."""

import hashlib
import os
from pathlib import Path

import tree_sitter_rust as tsrust
from tree_sitter import Language, Node, Parser

from refit.adapters.base import SandboxSpec, StackKind
from refit.indexing.graph import DependencyEdge, EdgeKind
from refit.indexing.ignore import is_excluded_file
from refit.models import CodeChunk, Finding, Patch

RUST_LANGUAGE = Language(tsrust.language())

RUST_EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "target",
        ".refit",
        ".venv",
        "node_modules",
    }
)

RUST_SANDBOX_DOCKERFILE = """FROM rust:1.84-slim
RUN rustup component add clippy rustfmt && useradd -m -u 65532 -s /bin/sh refit
USER 65532:65532
WORKDIR /workspace
"""


def _node_text(source_bytes: bytes, node: Node) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fid(kind: str, rel_path: Path, line: int, detail: str) -> str:
    return hashlib.sha256(f"{kind}:{rel_path.as_posix()}:{line}:{detail}".encode()).hexdigest()[:12]


def _is_within_root(candidate: Path, resolved_root: Path) -> bool:
    try:
        resolved = candidate.resolve(strict=True)
    except OSError:
        return False
    return resolved.is_relative_to(resolved_root)


class RustAdapter:
    """LanguageAdapter implementation for Rust crates and workspaces."""

    stack: StackKind = StackKind.RUST

    def detect(self, repo_path: Path) -> bool:
        """Return True if Cargo.toml or .rs files exist in repo_path."""
        if (repo_path / "Cargo.toml").exists():
            return True
        return len(self.iter_source_files(repo_path)) > 0

    def excluded_dirs(self) -> frozenset[str]:
        """Return Rust-specific excluded directories (target/, .git/, etc.)."""
        return RUST_EXCLUDED_DIRS

    def iter_source_files(self, repo_path: Path) -> list[Path]:
        """Return sorted relative paths to safe .rs source files."""
        resolved_root = repo_path.resolve(strict=True)
        discovered: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(resolved_root, followlinks=False):
            current = Path(dirpath)
            dirnames[:] = [
                d
                for d in sorted(dirnames)
                if d not in RUST_EXCLUDED_DIRS
                and not (
                    (current / d).is_symlink() and not _is_within_root(current / d, resolved_root)
                )
            ]
            for fname in sorted(filenames):
                if is_excluded_file(fname) or not fname.endswith(".rs"):
                    continue
                candidate = current / fname
                if _is_within_root(candidate, resolved_root):
                    discovered.append(candidate.relative_to(resolved_root))
        discovered.sort()
        return discovered

    def extract_chunks(self, rel_path: Path, source_bytes: bytes) -> list[CodeChunk]:
        """Extract syntax-aware Rust chunks (fn, struct, enum, trait, impl, mod)."""
        parser = Parser(RUST_LANGUAGE)
        tree = parser.parse(source_bytes)
        rel_posix = rel_path.as_posix()
        mod = rel_path.with_suffix("").as_posix().replace("/", "::")
        chunks: list[CodeChunk] = []

        for child in tree.root_node.children:
            symbol: str | None = None
            if child.type in (
                "function_item",
                "struct_item",
                "enum_item",
                "trait_item",
                "mod_item",
            ):
                name_node = child.child_by_field_name("name")
                if name_node is not None:
                    symbol = f"{mod}::{_node_text(source_bytes, name_node)}"
            elif child.type == "impl_item":
                type_node = child.child_by_field_name("type")
                if type_node is not None:
                    symbol = f"{mod}::impl<{_node_text(source_bytes, type_node)}>"

            if symbol is not None:
                raw = source_bytes[child.start_byte : child.end_byte]
                start_line = child.start_point.row + 1
                end_line = child.end_point.row + 1
                chunks.append(
                    CodeChunk(
                        id=f"{rel_posix}::{symbol}::{start_line}",
                        path=Path(rel_posix),
                        symbol=symbol,
                        start_line=start_line,
                        end_line=end_line,
                        content_hash=_hash_bytes(raw),
                        text=raw.decode("utf-8", errors="replace"),
                    )
                )
        return chunks

    def extract_dependencies(
        self,
        rel_path: Path,
        source_bytes: bytes,
    ) -> tuple[list[str], list[DependencyEdge]]:
        """Extract Rust use declarations and function call edges."""
        parser = Parser(RUST_LANGUAGE)
        tree = parser.parse(source_bytes)
        mod = rel_path.with_suffix("").as_posix().replace("/", "::")
        nodes: set[str] = {mod}
        edges: list[DependencyEdge] = []

        def walk(node: Node, caller: str) -> None:
            current_caller = caller
            if node.type == "use_declaration":
                arg = node.child_by_field_name("argument")
                if arg is not None:
                    target = _node_text(source_bytes, arg)
                    edges.append(DependencyEdge(source=mod, target=target, kind=EdgeKind.IMPORTS))
                    nodes.add(target)
            elif node.type == "function_item":
                name_node = node.child_by_field_name("name")
                if name_node is not None:
                    current_caller = f"{mod}::{_node_text(source_bytes, name_node)}"
                    nodes.add(current_caller)
            elif node.type == "call_expression":
                fn_node = node.child_by_field_name("function")
                if fn_node is not None:
                    fn_name = _node_text(source_bytes, fn_node)
                    edges.append(
                        DependencyEdge(source=current_caller, target=fn_name, kind=EdgeKind.CALLS)
                    )
                    nodes.add(fn_name)
            for child in node.children:
                walk(child, current_caller)

        walk(tree.root_node, mod)
        return sorted(nodes), edges

    def analyze_static(self, repo_path: Path) -> list[Finding]:
        """Detect Rust clone/allocation/iterator inefficiencies and unwrap risks."""
        resolved_repo = repo_path.resolve(strict=True)
        parser = Parser(RUST_LANGUAGE)
        findings: list[Finding] = []

        for rel_path in self.iter_source_files(resolved_repo):
            source_bytes = (resolved_repo / rel_path).read_bytes()
            tree = parser.parse(source_bytes)
            self._walk_findings(
                tree.root_node, source_bytes, rel_path, in_loop=False, findings=findings
            )

        findings.sort(key=lambda item: (item.path.as_posix(), item.span[0], item.kind, item.id))
        return findings

    def _walk_findings(
        self,
        node: Node,
        source_bytes: bytes,
        rel_path: Path,
        *,
        in_loop: bool,
        findings: list[Finding],
    ) -> None:
        next_loop = in_loop or node.type in (
            "for_expression",
            "while_expression",
            "loop_expression",
        )
        line = node.start_point.row + 1
        end_line = node.end_point.row + 1

        if node.type == "call_expression":
            fn_node = node.child_by_field_name("function")
            if fn_node is not None:
                fn_text = _node_text(source_bytes, fn_node)
                if next_loop and fn_text.endswith(".clone"):
                    findings.append(
                        Finding(
                            id=_fid("unnecessary_clone", rel_path, line, fn_text),
                            kind="unnecessary_clone",
                            path=rel_path,
                            span=(line, end_line),
                            severity="medium",
                            evidence=(
                                f"'{fn_text}()' inside loop; prefer borrowing (&T) if possible."
                            ),
                            source_tool="refit-rust-ast",
                        )
                    )
                if next_loop and fn_text in ("Vec::new", "String::new"):
                    findings.append(
                        Finding(
                            id=_fid("unnecessary_allocation", rel_path, line, fn_text),
                            kind="unnecessary_allocation",
                            path=rel_path,
                            span=(line, end_line),
                            severity="medium",
                            evidence=(
                                f"'{fn_text}()' allocated inside loop; reuse buffer or "
                                "Vec::with_capacity()."
                            ),
                            source_tool="refit-rust-ast",
                        )
                    )
                if fn_text.endswith(".unwrap"):
                    findings.append(
                        Finding(
                            id=_fid("panic_risk", rel_path, line, fn_text),
                            kind="panic_risk",
                            path=rel_path,
                            span=(line, end_line),
                            severity="low",
                            evidence=f"'{fn_text}()' may panic; prefer '?' or expect().",
                            source_tool="refit-rust-ast",
                        )
                    )

        for child in node.children:
            self._walk_findings(child, source_bytes, rel_path, in_loop=next_loop, findings=findings)

    def apply_codemods(self, repo_path: Path, rel_path: Path, task_id: str) -> Patch | None:
        """No deterministic Rust codemods in v2; handled via clippy/LLM."""
        _ = (repo_path, rel_path, task_id)
        return None

    def sandbox_spec(self) -> SandboxSpec:
        """Return the Rust Docker sandbox spec."""
        return SandboxSpec(
            image="refit-sandbox:rust1",
            dockerfile=RUST_SANDBOX_DOCKERFILE,
            test_command=["cargo", "test", "--offline"],
            lint_command=["cargo", "clippy", "--offline", "--", "-D", "warnings"],
            typecheck_command=["cargo", "check", "--offline"],
        )

    def parse_check(self, repo_dir: Path, rel_paths: list[Path]) -> bool:
        """Verify modified .rs files parse cleanly with tree-sitter-rust."""
        parser = Parser(RUST_LANGUAGE)
        for rel_path in rel_paths:
            if rel_path.suffix.lower() != ".rs":
                continue
            full = repo_dir / rel_path
            if full.exists() and parser.parse(full.read_bytes()).root_node.has_error:
                return False
        return True
