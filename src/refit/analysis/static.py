"""Static analysis using tree-sitter-python and Ruff (never executes target code)."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from tree_sitter import Node, Parser

from refit.indexing.ignore import iter_python_files
from refit.indexing.parser import PY_LANGUAGE
from refit.models import Finding

_DEPRECATED_CALLS: dict[str, str] = {
    "datetime.utcnow": "datetime.utcnow() is deprecated; use datetime.now(datetime.UTC).",
    "datetime.utcfromtimestamp": (
        "datetime.utcfromtimestamp() is deprecated; use datetime.fromtimestamp(ts, datetime.UTC)."
    ),
    "asyncio.get_event_loop": (
        "asyncio.get_event_loop() is deprecated in running loops; prefer asyncio.run()."
    ),
    "inspect.getargspec": "inspect.getargspec() was removed; use inspect.signature().",
    "assertEquals": "unittest.TestCase.assertEquals() was removed; use assertEqual().",
}

_LEGACY_TYPING_NAMES: frozenset[str] = frozenset(
    {"List", "Dict", "Tuple", "Set", "FrozenSet", "Optional"}
)


def _finding_id(kind: str, rel_path: Path, line: int, evidence: str) -> str:
    raw = f"{kind}:{rel_path.as_posix()}:{line}:{evidence}".encode()
    return hashlib.sha256(raw).hexdigest()[:12]


def _node_text(source_bytes: bytes, node: Node) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _walk_tree_sitter_findings(
    node: Node,
    source_bytes: bytes,
    rel_path: Path,
    findings: list[Finding],
) -> None:
    if node.type == "call":
        fn_node = node.child_by_field_name("function")
        if fn_node is not None:
            fn_text = _node_text(source_bytes, fn_node)
            if fn_text in _DEPRECATED_CALLS:
                line = node.start_point.row + 1
                end_line = node.end_point.row + 1
                findings.append(
                    Finding(
                        id=_finding_id("deprecated_api", rel_path, line, fn_text),
                        kind="deprecated_api",
                        path=rel_path,
                        span=(line, end_line),
                        severity="medium",
                        evidence=f"{fn_text}: {_DEPRECATED_CALLS[fn_text]}",
                        source_tool="refit-ast",
                    )
                )
            elif fn_text.startswith("subprocess.") or fn_text in ("Popen", "run", "call"):
                args_node = node.child_by_field_name("arguments")
                if args_node is not None:
                    args_text = _node_text(source_bytes, args_node)
                    if "shell=True" in args_text.replace(" ", ""):
                        line = node.start_point.row + 1
                        findings.append(
                            Finding(
                                id=_finding_id("security_risk", rel_path, line, "shell=True"),
                                kind="security_risk",
                                path=rel_path,
                                span=(line, node.end_point.row + 1),
                                severity="high",
                                evidence="subprocess call with shell=True; pass an argument list.",
                                source_tool="refit-ast",
                            )
                        )
    elif node.type == "import_from_statement":
        mod_node = node.child_by_field_name("module_name")
        if mod_node is not None and _node_text(source_bytes, mod_node) == "typing":
            for child in node.named_children:
                if child == mod_node:
                    continue
                imported = _node_text(source_bytes, child)
                if imported in _LEGACY_TYPING_NAMES:
                    line = node.start_point.row + 1
                    findings.append(
                        Finding(
                            id=_finding_id("legacy_typing", rel_path, line, imported),
                            kind="legacy_typing",
                            path=rel_path,
                            span=(line, node.end_point.row + 1),
                            severity="low",
                            evidence=(
                                f"typing.{imported} can be modernized to PEP 585/604 syntax."
                            ),
                            source_tool="refit-ast",
                        )
                    )

    for child in node.children:
        _walk_tree_sitter_findings(child, source_bytes, rel_path, findings)


def _run_ruff_findings(resolved_repo: Path, rel_files: list[Path]) -> list[Finding]:
    if not rel_files:
        return []

    ruff_bin = shutil.which("ruff")
    cmd = [ruff_bin] if ruff_bin is not None else [sys.executable, "-m", "ruff"]

    cmd.extend(["check", "--output-format", "json", "--no-fix"])
    cmd.extend(rel.as_posix() for rel in rel_files)

    try:
        proc = subprocess.run(
            cmd,
            cwd=resolved_repo,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []

    if not proc.stdout.strip():
        return []

    try:
        items = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return []

    findings: list[Finding] = []
    if not isinstance(items, list):
        return findings

    for item in items:
        if not isinstance(item, dict):
            continue
        filename = item.get("filename")
        code = str(item.get("code") or "RUFF")
        message = str(item.get("message") or "")
        location = item.get("location") or {}
        end_location = item.get("end_location") or location
        if not filename or not isinstance(location, dict):
            continue
        try:
            rel_path = Path(str(filename)).resolve().relative_to(resolved_repo)
        except ValueError:
            rel_path = Path(str(filename))
        start_line = max(1, int(location.get("row", 1)))
        end_line = max(start_line, int(end_location.get("row", start_line)))
        findings.append(
            Finding(
                id=_finding_id(f"ruff:{code}", rel_path, start_line, message),
                kind=f"lint:{code}",
                path=rel_path,
                span=(start_line, end_line),
                severity="low",
                evidence=f"[{code}] {message}",
                source_tool="ruff",
            )
        )
    return findings


def analyze_repository(repo_path: Path, *, include_ruff: bool = True) -> list[Finding]:
    """Run static analyzers on repo_path without executing target-repository code."""
    resolved_repo = repo_path.resolve(strict=True)
    rel_files = iter_python_files(resolved_repo)

    parser = Parser(PY_LANGUAGE)
    findings: list[Finding] = []

    if (resolved_repo / "setup.py").exists() and not (resolved_repo / "pyproject.toml").exists():
        findings.append(
            Finding(
                id=_finding_id("legacy_packaging", Path("setup.py"), 1, "setup.py"),
                kind="legacy_packaging",
                path=Path("setup.py"),
                span=(1, 1),
                severity="medium",
                evidence="setup.py found without pyproject.toml; consider migrating to PEP 621.",
                source_tool="refit-ast",
            )
        )

    for rel_path in rel_files:
        source_bytes = (resolved_repo / rel_path).read_bytes()
        tree = parser.parse(source_bytes)
        _walk_tree_sitter_findings(tree.root_node, source_bytes, rel_path, findings)

    if include_ruff:
        findings.extend(_run_ruff_findings(resolved_repo, rel_files))

    seen: set[str] = set()
    deduped: list[Finding] = []
    for f in findings:
        if f.id not in seen:
            seen.add(f.id)
            deduped.append(f)

    deduped.sort(key=lambda item: (item.path.as_posix(), item.span[0], item.kind, item.id))
    return deduped
