"""Unit tests for static dependency graph extraction."""

from pathlib import Path

from refit.indexing import EdgeKind, index_repository

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "repos"


def test_dependency_graph_edges_on_simple_pkg(tmp_path: Path) -> None:
    result = index_repository(FIXTURES / "simple_pkg", state_dir=tmp_path / "state")
    graph = result.graph

    assert "pkg.math_ops" in graph.imports_of("pkg.app")
    assert "pkg.app" in graph.importers_of("pkg.math_ops")

    callees = graph.callees_of("pkg.app.run_calc")
    assert "pkg.math_ops.add" in callees
    assert "pkg.math_ops.Calculator" in callees

    assert "pkg.math_ops.Calculator.multiply" in graph.callers_of("pkg.math_ops.add")
    assert any(e.kind is EdgeKind.CALLS and e.source == "pkg.app.run_calc" for e in graph.edges)
