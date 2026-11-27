"""Static performance analysis for Python LLM/inference and backend services."""

import hashlib
from pathlib import Path

from tree_sitter import Node, Parser

from refit.indexing.ignore import iter_python_files
from refit.indexing.parser import PY_LANGUAGE
from refit.models import Finding

_BLOCKING_IO_CALLS: frozenset[str] = frozenset(
    {
        "requests.get",
        "requests.post",
        "requests.put",
        "requests.delete",
        "urllib.request.urlopen",
        "time.sleep",
        "httpx.get",
        "httpx.post",
    }
)

_LOOP_BATCH_CALLS: frozenset[str] = frozenset(
    {
        "embed",
        "embed_documents",
        "encode",
        "create",
        "complete",
        "complete_structured",
        "post",
    }
)

_POOL_CONSTRUCTORS: frozenset[str] = frozenset(
    {
        "httpx.Client",
        "httpx.AsyncClient",
        "requests.Session",
    }
)

_LOOP_REPEATED_WORK: frozenset[str] = frozenset(
    {
        "json.loads",
        "json.dumps",
        "re.compile",
        "tiktoken.get_encoding",
        "tiktoken.encoding_for_model",
        "AutoTokenizer.from_pretrained",
    }
)


def _node_text(source_bytes: bytes, node: Node) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _fid(kind: str, rel_path: Path, line: int, msg: str) -> str:
    return hashlib.sha256(f"{kind}:{rel_path.as_posix()}:{line}:{msg}".encode()).hexdigest()[:12]


def _is_async_function(node: Node) -> bool:
    if node.type != "function_definition":
        return False
    return any(child.type == "async" for child in node.children)


def _walk_perf(
    node: Node,
    source_bytes: bytes,
    rel_path: Path,
    *,
    in_async: bool,
    in_loop: bool,
    findings: list[Finding],
) -> None:
    next_async = in_async or _is_async_function(node)
    if node.type == "function_definition" and not _is_async_function(node):
        next_async = False
    next_loop = in_loop or node.type in ("for_statement", "while_statement")

    if node.type == "call":
        fn_node = node.child_by_field_name("function")
        if fn_node is not None:
            fn_text = _node_text(source_bytes, fn_node)
            line = node.start_point.row + 1
            end_line = node.end_point.row + 1

            if next_async and fn_text in _BLOCKING_IO_CALLS:
                findings.append(
                    Finding(
                        id=_fid("async_blocking_io", rel_path, line, fn_text),
                        kind="async_blocking_io",
                        path=rel_path,
                        span=(line, end_line),
                        severity="high",
                        evidence=(
                            f"Blocking call '{fn_text}()' inside async function; "
                            "use an async client (e.g. httpx.AsyncClient) or asyncio.sleep."
                        ),
                        source_tool="refit-py-perf",
                    )
                )

            if fn_text in _POOL_CONSTRUCTORS:
                findings.append(
                    Finding(
                        id=_fid("missing_connection_pooling", rel_path, line, fn_text),
                        kind="missing_connection_pooling",
                        path=rel_path,
                        span=(line, end_line),
                        severity="medium",
                        evidence=(
                            f"'{fn_text}()' instantiated per call; reuse a shared client "
                            "for connection pooling."
                        ),
                        source_tool="refit-py-perf",
                    )
                )

            if next_loop:
                attr_name = fn_text.rsplit(".", 1)[-1]
                if attr_name in _LOOP_BATCH_CALLS:
                    findings.append(
                        Finding(
                            id=_fid("unbatched_inference_loop", rel_path, line, fn_text),
                            kind="unbatched_inference_loop",
                            path=rel_path,
                            span=(line, end_line),
                            severity="medium",
                            evidence=(
                                f"Call '{fn_text}()' inside a loop; consider request batching "
                                "or response caching."
                            ),
                            source_tool="refit-py-perf",
                        )
                    )
                if fn_text in _LOOP_REPEATED_WORK:
                    findings.append(
                        Finding(
                            id=_fid(
                                "repeated_serialization_or_tokenization", rel_path, line, fn_text
                            ),
                            kind="repeated_serialization_or_tokenization",
                            path=rel_path,
                            span=(line, end_line),
                            severity="medium",
                            evidence=(
                                f"'{fn_text}()' inside a loop; hoist initialization/caching "
                                "outside the loop."
                            ),
                            source_tool="refit-py-perf",
                        )
                    )

    for child in node.children:
        _walk_perf(
            child,
            source_bytes,
            rel_path,
            in_async=next_async,
            in_loop=next_loop,
            findings=findings,
        )


def analyze_python_perf(repo_path: Path) -> list[Finding]:
    """Detect Python LLM/inference & backend service performance anti-patterns."""
    resolved_repo = repo_path.resolve(strict=True)
    parser = Parser(PY_LANGUAGE)
    findings: list[Finding] = []

    for rel_path in iter_python_files(resolved_repo):
        source_bytes = (resolved_repo / rel_path).read_bytes()
        tree = parser.parse(source_bytes)
        _walk_perf(
            tree.root_node,
            source_bytes,
            rel_path,
            in_async=False,
            in_loop=False,
            findings=findings,
        )

    return findings
