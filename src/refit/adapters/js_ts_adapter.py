"""JS/TS, MERN, and React/Frontend LanguageAdapter using tree-sitter."""

import difflib
import hashlib
import os
import re
from pathlib import Path

import tree_sitter_javascript as tsjs
import tree_sitter_typescript as tsts
from tree_sitter import Language, Node, Parser

from refit.adapters.base import SandboxSpec, StackKind
from refit.indexing.graph import DependencyEdge, EdgeKind
from refit.indexing.ignore import is_excluded_file
from refit.models import CodeChunk, Finding, Patch

JS_LANGUAGE = Language(tsjs.language())
TS_LANGUAGE = Language(tsts.language_typescript())
TSX_LANGUAGE = Language(tsts.language_tsx())

JS_TS_EXTENSIONS: frozenset[str] = frozenset({".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts"})

JS_TS_EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        ".next",
        "dist",
        "build",
        ".turbo",
        "coverage",
        ".refit",
        ".venv",
        "__pycache__",
    }
)

NODE_SANDBOX_DOCKERFILE = """FROM node:22-slim
RUN npm install -g typescript eslint vitest && useradd -m -u 65532 -s /bin/sh refit
USER 65532:65532
WORKDIR /workspace
"""

_DEPRECATED_JS_APIS: dict[str, str] = {
    "componentWillMount": "Legacy React lifecycle componentWillMount is deprecated; use useEffect.",
    "componentWillReceiveProps": "Legacy componentWillReceiveProps is deprecated.",
    "ReactDOM.render": "ReactDOM.render is deprecated in React 18+; use createRoot().",
    "url.parse": "url.parse() is deprecated in Node; use new URL().",
}

_IO_CALL_NAMES: frozenset[str] = frozenset(
    {"fetch", "get", "post", "put", "delete", "findOne", "findById", "save", "create"}
)

_CJS_REQUIRE_RE = re.compile(
    r"""^(const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*require\((["'])([^"']+)\3\)\s*;?\s*$""",
    re.MULTILINE,
)


def _language_for_path(rel_path: Path) -> Language:
    suffix = rel_path.suffix.lower()
    if suffix == ".tsx":
        return TSX_LANGUAGE
    if suffix in (".ts", ".mts", ".cts"):
        return TS_LANGUAGE
    return JS_LANGUAGE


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


class JsTsAdapter:
    """LanguageAdapter for JavaScript, TypeScript, MERN, and React/Next.js repos."""

    stack: StackKind = StackKind.JS_TS

    def detect(self, repo_path: Path) -> bool:
        """Return True if package.json, tsconfig.json, or JS/TS files exist."""
        if (repo_path / "package.json").exists() or (repo_path / "tsconfig.json").exists():
            return True
        return len(self.iter_source_files(repo_path)) > 0

    def excluded_dirs(self) -> frozenset[str]:
        """Return JS/TS excluded directories (node_modules, .next, dist, etc.)."""
        return JS_TS_EXCLUDED_DIRS

    def iter_source_files(self, repo_path: Path) -> list[Path]:
        """Return sorted relative paths to safe JS/TS/JSX/TSX source files."""
        resolved_root = repo_path.resolve(strict=True)
        discovered: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(resolved_root, followlinks=False):
            current = Path(dirpath)
            dirnames[:] = [
                d
                for d in sorted(dirnames)
                if d not in JS_TS_EXCLUDED_DIRS
                and not (
                    (current / d).is_symlink() and not _is_within_root(current / d, resolved_root)
                )
            ]
            for fname in sorted(filenames):
                if is_excluded_file(fname) or Path(fname).suffix.lower() not in JS_TS_EXTENSIONS:
                    continue
                candidate = current / fname
                if _is_within_root(candidate, resolved_root):
                    discovered.append(candidate.relative_to(resolved_root))
        discovered.sort()
        return discovered

    def extract_chunks(self, rel_path: Path, source_bytes: bytes) -> list[CodeChunk]:
        """Extract syntax-aware JS/TS/TSX chunks (functions, classes, components, types)."""
        parser = Parser(_language_for_path(rel_path))
        tree = parser.parse(source_bytes)
        root = tree.root_node
        rel_posix = rel_path.as_posix()
        mod = rel_path.with_suffix("").as_posix().replace("/", ".")
        chunks: list[CodeChunk] = []

        for child in root.children:
            node = child
            if child.type == "export_statement":
                decl = child.child_by_field_name("declaration")
                if decl is not None:
                    node = decl

            symbol: str | None = None
            if node.type in (
                "function_declaration",
                "class_declaration",
                "interface_declaration",
                "type_alias_declaration",
            ):
                name_node = node.child_by_field_name("name")
                if name_node is not None:
                    symbol = f"{mod}.{_node_text(source_bytes, name_node)}"
            elif node.type in ("lexical_declaration", "variable_declaration"):
                for decl in node.named_children:
                    if decl.type == "variable_declarator":
                        name_node = decl.child_by_field_name("name")
                        val_node = decl.child_by_field_name("value")
                        if (
                            name_node is not None
                            and val_node is not None
                            and val_node.type
                            in (
                                "arrow_function",
                                "function_expression",
                            )
                        ):
                            symbol = f"{mod}.{_node_text(source_bytes, name_node)}"
                            break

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
        """Extract ES import / CJS require edges and static call edges."""
        parser = Parser(_language_for_path(rel_path))
        tree = parser.parse(source_bytes)
        mod = rel_path.with_suffix("").as_posix().replace("/", ".")
        nodes: set[str] = {mod}
        edges: list[DependencyEdge] = []

        def walk(node: Node, caller: str) -> None:
            current_caller = caller
            if node.type == "import_statement":
                src_node = node.child_by_field_name("source")
                if src_node is not None:
                    target = _node_text(source_bytes, src_node).strip("\"'")
                    edges.append(DependencyEdge(source=mod, target=target, kind=EdgeKind.IMPORTS))
                    nodes.add(target)
            elif node.type == "function_declaration":
                name_node = node.child_by_field_name("name")
                if name_node is not None:
                    current_caller = f"{mod}.{_node_text(source_bytes, name_node)}"
                    nodes.add(current_caller)
            elif node.type == "call_expression":
                fn_node = node.child_by_field_name("function")
                if fn_node is not None:
                    fn_name = _node_text(source_bytes, fn_node)
                    if fn_name == "require":
                        args_node = node.child_by_field_name("arguments")
                        if args_node is not None and args_node.named_children:
                            arg0 = _node_text(source_bytes, args_node.named_children[0]).strip(
                                "\"'"
                            )
                            edges.append(
                                DependencyEdge(source=mod, target=arg0, kind=EdgeKind.IMPORTS)
                            )
                            nodes.add(arg0)
                    else:
                        edges.append(
                            DependencyEdge(
                                source=current_caller, target=fn_name, kind=EdgeKind.CALLS
                            )
                        )
                        nodes.add(fn_name)
            for child in node.children:
                walk(child, current_caller)

        walk(tree.root_node, mod)
        return sorted(nodes), edges

    def analyze_static(self, repo_path: Path) -> list[Finding]:
        """Detect CJS, deprecated React/Node APIs, N+1 I/O, bundle bloat, and a11y issues."""
        resolved_repo = repo_path.resolve(strict=True)
        findings: list[Finding] = []

        for rel_path in self.iter_source_files(resolved_repo):
            source_bytes = (resolved_repo / rel_path).read_bytes()
            parser = Parser(_language_for_path(rel_path))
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
            "for_statement",
            "for_in_statement",
            "while_statement",
            "do_statement",
        )
        line = node.start_point.row + 1
        end_line = node.end_point.row + 1

        if node.type == "import_statement":
            text = _node_text(source_bytes, node)
            if "* as " in text or 'from "lodash"' in text or "from 'lodash'" in text:
                findings.append(
                    Finding(
                        id=_fid("large_bundle_import", rel_path, line, text),
                        kind="large_bundle_import",
                        path=rel_path,
                        span=(line, end_line),
                        severity="medium",
                        evidence=f"Broad import hurts tree-shaking/bundle size: {text.strip()}",
                        source_tool="refit-js-ast",
                    )
                )

        if node.type == "member_expression" and _node_text(source_bytes, node) == "module.exports":
            findings.append(
                Finding(
                    id=_fid("cjs_module", rel_path, line, "module.exports"),
                    kind="cjs_module",
                    path=rel_path,
                    span=(line, end_line),
                    severity="low",
                    evidence="CommonJS module.exports found; consider migrating to ESM export.",
                    source_tool="refit-js-ast",
                )
            )

        if node.type == "call_expression":
            fn_node = node.child_by_field_name("function")
            if fn_node is not None:
                fn_text = _node_text(source_bytes, fn_node)
                if fn_text == "require":
                    findings.append(
                        Finding(
                            id=_fid("cjs_module", rel_path, line, "require"),
                            kind="cjs_module",
                            path=rel_path,
                            span=(line, end_line),
                            severity="low",
                            evidence="CommonJS require() found; consider migrating to ESM import.",
                            source_tool="refit-js-ast",
                        )
                    )
                if fn_text in _DEPRECATED_JS_APIS:
                    findings.append(
                        Finding(
                            id=_fid("deprecated_api", rel_path, line, fn_text),
                            kind="deprecated_api",
                            path=rel_path,
                            span=(line, end_line),
                            severity="medium",
                            evidence=_DEPRECATED_JS_APIS[fn_text],
                            source_tool="refit-js-ast",
                        )
                    )
                short_fn = fn_text.rsplit(".", 1)[-1]
                if next_loop and short_fn in _IO_CALL_NAMES:
                    findings.append(
                        Finding(
                            id=_fid("n_plus_one_io", rel_path, line, fn_text),
                            kind="n_plus_one_io",
                            path=rel_path,
                            span=(line, end_line),
                            severity="high",
                            evidence=(
                                f"Repeated I/O '{fn_text}()' inside loop; batch or Promise.all."
                            ),
                            source_tool="refit-js-ast",
                        )
                    )
                if short_fn == "map":
                    call_text = _node_text(source_bytes, node)
                    if "<" in call_text and "key=" not in call_text:
                        findings.append(
                            Finding(
                                id=_fid("react_a11y_or_perf", rel_path, line, "missing_key"),
                                kind="react_a11y_or_perf",
                                path=rel_path,
                                span=(line, end_line),
                                severity="medium",
                                evidence="JSX list .map() appears to be missing a stable key prop.",
                                source_tool="refit-js-ast",
                            )
                        )

        if node.type == "new_expression":
            ctor = node.child_by_field_name("constructor")
            if ctor is not None and _node_text(source_bytes, ctor) == "Buffer":
                findings.append(
                    Finding(
                        id=_fid("deprecated_api", rel_path, line, "new Buffer"),
                        kind="deprecated_api",
                        path=rel_path,
                        span=(line, end_line),
                        severity="high",
                        evidence="new Buffer() is deprecated; use Buffer.from() or Buffer.alloc().",
                        source_tool="refit-js-ast",
                    )
                )

        if node.type in ("jsx_self_closing_element", "jsx_opening_element"):
            tag_node = node.child_by_field_name("name")
            if tag_node is not None:
                tag = _node_text(source_bytes, tag_node)
                elem_text = _node_text(source_bytes, node)
                if tag == "img" and "alt=" not in elem_text:
                    findings.append(
                        Finding(
                            id=_fid("react_a11y_or_perf", rel_path, line, "img_alt"),
                            kind="react_a11y_or_perf",
                            path=rel_path,
                            span=(line, end_line),
                            severity="medium",
                            evidence="<img> element is missing an alt attribute for accessibility.",
                            source_tool="refit-js-ast",
                        )
                    )
                if tag in ("div", "span") and "onClick=" in elem_text:
                    findings.append(
                        Finding(
                            id=_fid("react_a11y_or_perf", rel_path, line, "clickable_div"),
                            kind="react_a11y_or_perf",
                            path=rel_path,
                            span=(line, end_line),
                            severity="medium",
                            evidence=f"Clickable <{tag}> found; prefer semantic <button>.",
                            source_tool="refit-js-ast",
                        )
                    )

        for child in node.children:
            self._walk_findings(child, source_bytes, rel_path, in_loop=next_loop, findings=findings)

    def apply_codemods(self, repo_path: Path, rel_path: Path, task_id: str) -> Patch | None:
        """Apply deterministic CJS->ESM import codemod on simple require() statements."""
        target = repo_path / rel_path
        original = target.read_text(encoding="utf-8")
        modified = _CJS_REQUIRE_RE.sub(r'import \2 from "\4";', original)
        if modified == original:
            return None
        rel_posix = rel_path.as_posix()
        diff = "".join(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                modified.splitlines(keepends=True),
                fromfile=f"a/{rel_posix}",
                tofile=f"b/{rel_posix}",
            )
        )
        return Patch(
            task_id=task_id,
            diff=diff,
            rationale=f"Convert CommonJS require() to ESM import in {rel_posix}.",
            citations=[],
            generator="codemod:js_ts",
        )

    def sandbox_spec(self) -> SandboxSpec:
        """Return the Node 22 Docker sandbox spec."""
        return SandboxSpec(
            image="refit-sandbox:node22",
            dockerfile=NODE_SANDBOX_DOCKERFILE,
            test_command=["npx", "vitest", "run"],
            lint_command=["npx", "eslint", "."],
            typecheck_command=["npx", "tsc", "--noEmit"],
        )

    def parse_check(self, repo_dir: Path, rel_paths: list[Path]) -> bool:
        """Verify modified JS/TS/TSX files parse cleanly with tree-sitter."""
        for rel_path in rel_paths:
            if rel_path.suffix.lower() not in JS_TS_EXTENSIONS:
                continue
            full = repo_dir / rel_path
            if full.exists():
                parser = Parser(_language_for_path(rel_path))
                if parser.parse(full.read_bytes()).root_node.has_error:
                    return False
        return True
