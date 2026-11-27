"""Static dependency graph extraction using tree-sitter (no code execution)."""

from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field
from tree_sitter import Node, Parser

from refit.indexing.parser import PY_LANGUAGE, module_name_from_path


class EdgeKind(StrEnum):
    """Relationship kind between code symbols or modules."""

    IMPORTS = "imports"
    CALLS = "calls"


class DependencyEdge(BaseModel):
    """Directed edge in the static dependency graph."""

    source: str
    target: str
    kind: EdgeKind


class DependencyGraph(BaseModel):
    """Static import and call dependency graph for a repository."""

    nodes: list[str] = Field(default_factory=list)
    edges: list[DependencyEdge] = Field(default_factory=list)

    def callers_of(self, symbol: str) -> list[str]:
        """Return sorted symbols that call the given symbol."""
        return sorted(
            {e.source for e in self.edges if e.kind is EdgeKind.CALLS and e.target == symbol}
        )

    def callees_of(self, symbol: str) -> list[str]:
        """Return sorted symbols called by the given symbol."""
        return sorted(
            {e.target for e in self.edges if e.kind is EdgeKind.CALLS and e.source == symbol}
        )

    def importers_of(self, module: str) -> list[str]:
        """Return sorted modules that import the given module."""
        return sorted(
            {e.source for e in self.edges if e.kind is EdgeKind.IMPORTS and e.target == module}
        )

    def imports_of(self, module: str) -> list[str]:
        """Return sorted modules imported by the given module."""
        return sorted(
            {e.target for e in self.edges if e.kind is EdgeKind.IMPORTS and e.source == module}
        )


def _node_text(source_bytes: bytes, node: Node) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _resolve_relative_module(current_mod: str, rel_path: Path, raw_module: str) -> str:
    """Resolve a relative import (e.g. '.utils' or '..core') against current_mod."""
    dots = 0
    for ch in raw_module:
        if ch == ".":
            dots += 1
        else:
            break
    remainder = raw_module[dots:]
    if dots == 0:
        return raw_module

    parts = current_mod.split(".") if current_mod and current_mod != "__root__" else []
    if rel_path.name != "__init__.py" and parts:
        parts = parts[:-1]
    up = dots - 1
    if up > 0:
        parts = parts[:-up] if up <= len(parts) else []
    if remainder:
        parts.extend(remainder.split("."))
    return ".".join(parts) if parts else remainder


def _collect_imports(
    root: Node,
    source_bytes: bytes,
    mod_name: str,
    rel_path: Path,
) -> tuple[list[DependencyEdge], dict[str, str]]:
    """Extract module import edges and local alias -> qualified target mappings."""
    edges: list[DependencyEdge] = []
    aliases: dict[str, str] = {}

    for child in root.children:
        if child.type == "import_statement":
            for named in child.named_children:
                if named.type == "dotted_name":
                    target = _node_text(source_bytes, named)
                    edges.append(
                        DependencyEdge(source=mod_name, target=target, kind=EdgeKind.IMPORTS)
                    )
                    aliases[target.split(".")[0]] = target.split(".")[0]
                elif named.type == "aliased_import":
                    name_node = named.child_by_field_name("name")
                    alias_node = named.child_by_field_name("alias")
                    if name_node is not None:
                        target = _node_text(source_bytes, name_node)
                        edges.append(
                            DependencyEdge(source=mod_name, target=target, kind=EdgeKind.IMPORTS)
                        )
                        alias = (
                            _node_text(source_bytes, alias_node)
                            if alias_node is not None
                            else target.split(".")[0]
                        )
                        aliases[alias] = target
        elif child.type == "import_from_statement":
            mod_node = child.child_by_field_name("module_name")
            if mod_node is None:
                continue
            raw_mod = _node_text(source_bytes, mod_node)
            resolved_mod = _resolve_relative_module(mod_name, rel_path, raw_mod)
            if resolved_mod:
                edges.append(
                    DependencyEdge(source=mod_name, target=resolved_mod, kind=EdgeKind.IMPORTS)
                )
            for item in child.named_children:
                if item == mod_node:
                    continue
                if item.type == "dotted_name":
                    sym = _node_text(source_bytes, item)
                    aliases[sym] = f"{resolved_mod}.{sym}" if resolved_mod else sym
                elif item.type == "aliased_import":
                    name_node = item.child_by_field_name("name")
                    alias_node = item.child_by_field_name("alias")
                    if name_node is not None:
                        sym = _node_text(source_bytes, name_node)
                        alias = _node_text(source_bytes, alias_node) if alias_node else sym
                        aliases[alias] = f"{resolved_mod}.{sym}" if resolved_mod else sym

    return edges, aliases


def _collect_local_symbols(root: Node, source_bytes: bytes, mod_name: str) -> set[str]:
    """Collect top-level function and class names defined in the module."""
    local: set[str] = set()
    for child in root.children:
        target = child.child_by_field_name("definition") or child
        if target.type in ("function_definition", "class_definition"):
            name_node = target.child_by_field_name("name")
            if name_node is not None:
                local.add(f"{mod_name}.{_node_text(source_bytes, name_node)}")
    return local


def _walk_calls(
    node: Node,
    source_bytes: bytes,
    caller_symbol: str,
    mod_name: str,
    aliases: dict[str, str],
    local_symbols: set[str],
    edges: list[DependencyEdge],
) -> None:
    if node.type == "call":
        fn_node = node.child_by_field_name("function")
        if fn_node is not None:
            fn_text = _node_text(source_bytes, fn_node)
            if fn_node.type == "identifier":
                if fn_text in aliases:
                    edges.append(
                        DependencyEdge(
                            source=caller_symbol, target=aliases[fn_text], kind=EdgeKind.CALLS
                        )
                    )
                elif f"{mod_name}.{fn_text}" in local_symbols:
                    edges.append(
                        DependencyEdge(
                            source=caller_symbol,
                            target=f"{mod_name}.{fn_text}",
                            kind=EdgeKind.CALLS,
                        )
                    )
            elif fn_node.type == "attribute":
                obj_node = fn_node.child_by_field_name("object")
                attr_node = fn_node.child_by_field_name("attribute")
                if obj_node is not None and attr_node is not None:
                    obj_name = _node_text(source_bytes, obj_node)
                    attr_name = _node_text(source_bytes, attr_node)
                    if obj_name in aliases:
                        edges.append(
                            DependencyEdge(
                                source=caller_symbol,
                                target=f"{aliases[obj_name]}.{attr_name}",
                                kind=EdgeKind.CALLS,
                            )
                        )
    for child in node.children:
        _walk_calls(child, source_bytes, caller_symbol, mod_name, aliases, local_symbols, edges)


def extract_file_dependencies(
    rel_path: Path,
    source_bytes: bytes,
) -> tuple[list[str], list[DependencyEdge]]:
    """Extract nodes and static import/call edges from one Python file."""
    parser = Parser(PY_LANGUAGE)
    tree = parser.parse(source_bytes)
    root = tree.root_node

    mod_name = module_name_from_path(rel_path)
    import_edges, aliases = _collect_imports(root, source_bytes, mod_name, rel_path)
    local_symbols = _collect_local_symbols(root, source_bytes, mod_name)

    nodes: set[str] = {mod_name, *local_symbols}
    edges: list[DependencyEdge] = list(import_edges)

    for child in root.children:
        target = child.child_by_field_name("definition") or child
        if target.type == "function_definition":
            name_node = target.child_by_field_name("name")
            if name_node is None:
                continue
            caller = f"{mod_name}.{_node_text(source_bytes, name_node)}"
            nodes.add(caller)
            _walk_calls(target, source_bytes, caller, mod_name, aliases, local_symbols, edges)
        elif target.type == "class_definition":
            cls_name_node = target.child_by_field_name("name")
            body = target.child_by_field_name("body")
            if cls_name_node is None or body is None:
                continue
            cls_qual = f"{mod_name}.{_node_text(source_bytes, cls_name_node)}"
            nodes.add(cls_qual)
            for member in body.children:
                m_target = member.child_by_field_name("definition") or member
                if m_target.type != "function_definition":
                    continue
                m_name_node = m_target.child_by_field_name("name")
                if m_name_node is None:
                    continue
                caller = f"{cls_qual}.{_node_text(source_bytes, m_name_node)}"
                nodes.add(caller)
                _walk_calls(m_target, source_bytes, caller, mod_name, aliases, local_symbols, edges)

    return sorted(nodes), edges


def build_dependency_graph(
    file_entries: dict[str, tuple[list[str], list[DependencyEdge]]],
) -> DependencyGraph:
    """Aggregate per-file nodes and edges into a deduplicated DependencyGraph."""
    all_nodes: set[str] = set()
    edge_keys: set[tuple[str, str, EdgeKind]] = set()
    all_edges: list[DependencyEdge] = []

    for nodes, edges in file_entries.values():
        all_nodes.update(nodes)
        for edge in edges:
            key = (edge.source, edge.target, edge.kind)
            if key not in edge_keys:
                edge_keys.add(key)
                all_edges.append(edge)
                all_nodes.add(edge.source)
                all_nodes.add(edge.target)

    all_edges.sort(key=lambda e: (e.kind.value, e.source, e.target))
    return DependencyGraph(nodes=sorted(all_nodes), edges=all_edges)
