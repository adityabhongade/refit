"""Deterministic LibCST codemods producing unified diff patches."""

import difflib
from pathlib import Path

import libcst as cst

from refit.models import Patch

_BUILTIN_GENERICS: dict[str, str] = {
    "List": "list",
    "Dict": "dict",
    "Tuple": "tuple",
    "Set": "set",
    "FrozenSet": "frozenset",
}


class ModernizeDatetimeUtcnowTransformer(cst.CSTTransformer):
    """Replace datetime.utcnow() with datetime.now(UTC) or datetime.datetime.now(datetime.UTC)."""

    def __init__(self) -> None:
        self.needs_utc_import = False
        self.has_utc_import = False

    def visit_ImportFrom(self, node: cst.ImportFrom) -> None:
        if (
            isinstance(node.module, cst.Name)
            and node.module.value == "datetime"
            and isinstance(node.names, tuple | list)
        ):
            for alias in node.names:
                if isinstance(alias.name, cst.Name) and alias.name.value == "UTC":
                    self.has_utc_import = True

    def leave_Call(self, original_node: cst.Call, updated_node: cst.Call) -> cst.BaseExpression:
        _ = original_node
        func = updated_node.func
        if (
            isinstance(func, cst.Attribute)
            and func.attr.value == "utcnow"
            and len(updated_node.args) == 0
        ):
            if isinstance(func.value, cst.Name) and func.value.value == "datetime":
                self.needs_utc_import = True
                new_func = func.with_changes(attr=cst.Name("now"))
                return updated_node.with_changes(
                    func=new_func, args=[cst.Arg(value=cst.Name("UTC"))]
                )
            if (
                isinstance(func.value, cst.Attribute)
                and func.value.attr.value == "datetime"
                and isinstance(func.value.value, cst.Name)
                and func.value.value.value == "datetime"
            ):
                new_func = func.with_changes(attr=cst.Name("now"))
                utc_arg = cst.Arg(
                    value=cst.Attribute(value=cst.Name("datetime"), attr=cst.Name("UTC"))
                )
                return updated_node.with_changes(func=new_func, args=[utc_arg])
        return updated_node

    def leave_Module(
        self,
        original_node: cst.Module,
        updated_node: cst.Module,
    ) -> cst.Module:
        _ = original_node
        if not self.needs_utc_import or self.has_utc_import:
            return updated_node

        new_body: list[cst.SimpleStatementLine | cst.BaseCompoundStatement] = []
        added = False
        for stmt in updated_node.body:
            if not added and isinstance(stmt, cst.SimpleStatementLine):
                new_small: list[cst.BaseSmallStatement] = []
                for small in stmt.body:
                    if (
                        not added
                        and isinstance(small, cst.ImportFrom)
                        and isinstance(small.module, cst.Name)
                        and small.module.value == "datetime"
                        and isinstance(small.names, tuple)
                    ):
                        added = True
                        new_names = (*small.names, cst.ImportAlias(name=cst.Name("UTC")))
                        small = small.with_changes(names=new_names)
                    new_small.append(small)
                stmt = stmt.with_changes(body=new_small)
            new_body.append(stmt)
        return updated_node.with_changes(body=new_body)


class ModernizeLegacyTypingTransformer(cst.CSTTransformer):
    """Replace typing List/Dict/Tuple/Set/FrozenSet/Optional with PEP 585/604 syntax."""

    def leave_Subscript(
        self,
        original_node: cst.Subscript,
        updated_node: cst.Subscript,
    ) -> cst.BaseExpression:
        _ = original_node
        if isinstance(updated_node.value, cst.Name):
            name = updated_node.value.value
            if name in _BUILTIN_GENERICS:
                return updated_node.with_changes(value=cst.Name(_BUILTIN_GENERICS[name]))
            if name == "Optional" and len(updated_node.slice) == 1:
                inner = updated_node.slice[0].slice
                if isinstance(inner, cst.Index):
                    return cst.BinaryOperation(
                        left=inner.value,
                        operator=cst.BitOr(),
                        right=cst.Name("None"),
                    )
        return updated_node


def apply_codemods(repo_path: Path, rel_path: Path, task_id: str) -> Patch | None:
    """Apply deterministic LibCST codemods to rel_path and return a Patch if changed."""
    target_file = repo_path / rel_path
    original = target_file.read_text(encoding="utf-8")
    tree = cst.parse_module(original)

    modified = tree.visit(ModernizeDatetimeUtcnowTransformer())
    modified = modified.visit(ModernizeLegacyTypingTransformer())

    if modified.code == original:
        return None

    rel_posix = rel_path.as_posix()
    diff_lines = list(
        difflib.unified_diff(
            original.splitlines(keepends=True),
            modified.code.splitlines(keepends=True),
            fromfile=f"a/{rel_posix}",
            tofile=f"b/{rel_posix}",
        )
    )
    return Patch(
        task_id=task_id,
        diff="".join(diff_lines),
        rationale=f"Deterministic LibCST modernization on {rel_posix}.",
        citations=[],
        generator="codemod",
    )
