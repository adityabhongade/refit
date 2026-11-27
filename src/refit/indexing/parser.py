"""Syntax-aware Python code chunking using tree-sitter."""

import hashlib
from pathlib import Path

import tree_sitter_python as tspython
from tree_sitter import Language, Node, Parser

from refit.models import CodeChunk

PY_LANGUAGE = Language(tspython.language())


def module_name_from_path(rel_path: Path) -> str:
    """Convert a relative Python file path into a dotted module name."""
    parts = list(rel_path.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) if parts else "__root__"


def _hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _node_text(source_bytes: bytes, node: Node) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _unwrap_decorated(node: Node) -> Node:
    if node.type == "decorated_definition":
        definition = node.child_by_field_name("definition")
        if definition is not None:
            return definition
    return node


def _extract_class_methods(
    rel_posix: str,
    class_qualname: str,
    class_node: Node,
    source_bytes: bytes,
) -> list[CodeChunk]:
    chunks: list[CodeChunk] = []
    body = class_node.child_by_field_name("body")
    if body is None:
        return chunks

    for child in body.children:
        target = _unwrap_decorated(child)
        if target.type != "function_definition":
            continue
        name_node = target.child_by_field_name("name")
        if name_node is None:
            continue
        method_name = _node_text(source_bytes, name_node)
        symbol = f"{class_qualname}.{method_name}"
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


def extract_chunks(rel_path: Path, source_bytes: bytes) -> list[CodeChunk]:
    """Extract syntax-aware CodeChunks (module header, classes, functions, methods)."""
    parser = Parser(PY_LANGUAGE)
    tree = parser.parse(source_bytes)
    root = tree.root_node

    rel_posix = rel_path.as_posix()
    mod_name = module_name_from_path(rel_path)
    chunks: list[CodeChunk] = []

    header_nodes: list[Node] = []
    seen_definition = False

    for child in root.children:
        target = _unwrap_decorated(child)
        if target.type in ("function_definition", "class_definition"):
            seen_definition = True
            name_node = target.child_by_field_name("name")
            if name_node is None:
                continue
            def_name = _node_text(source_bytes, name_node)
            symbol = f"{mod_name}.{def_name}"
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
            if target.type == "class_definition":
                chunks.extend(_extract_class_methods(rel_posix, symbol, target, source_bytes))
        elif not seen_definition and child.type != "ERROR":
            header_nodes.append(child)

    if header_nodes:
        start_byte = header_nodes[0].start_byte
        end_byte = header_nodes[-1].end_byte
        raw = source_bytes[start_byte:end_byte]
        if raw.strip():
            start_line = header_nodes[0].start_point.row + 1
            end_line = header_nodes[-1].end_point.row + 1
            header_chunk = CodeChunk(
                id=f"{rel_posix}::{mod_name}.__module__::{start_line}",
                path=Path(rel_posix),
                symbol=f"{mod_name}.__module__",
                start_line=start_line,
                end_line=end_line,
                content_hash=_hash_bytes(raw),
                text=raw.decode("utf-8", errors="replace"),
            )
            chunks.insert(0, header_chunk)

    return chunks
