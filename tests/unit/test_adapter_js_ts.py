"""Unit tests for JsTsAdapter (JS/TS, MERN, and React/UI)."""

from pathlib import Path

from refit.adapters import AdapterRegistry, JsTsAdapter, StackKind

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "repos"


def test_js_ts_adapter_indexing_exclusions_and_codemod(tmp_path: Path) -> None:
    registry = AdapterRegistry()
    detected = registry.detect_adapters(FIXTURES / "js_mern")
    assert any(a.stack is StackKind.JS_TS for a in detected)

    adapter = JsTsAdapter()
    files = adapter.iter_source_files(FIXTURES / "js_mern")
    assert files == [Path("server.js")]

    chunks = adapter.extract_chunks(
        Path("server.js"), (FIXTURES / "js_mern" / "server.js").read_bytes()
    )
    assert any(c.symbol == "server.loadUsers" for c in chunks)

    _, edges = adapter.extract_dependencies(
        Path("server.js"), (FIXTURES / "js_mern" / "server.js").read_bytes()
    )
    assert any(e.target == "express" for e in edges)

    findings = adapter.analyze_static(FIXTURES / "js_mern")
    kinds = {f.kind for f in findings}
    assert "cjs_module" in kinds
    assert "large_bundle_import" in kinds
    assert "n_plus_one_io" in kinds

    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "dep.js").write_text("export const x = 1;\n", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (tmp_path / "index.js").write_text('const fs = require("fs");\n', encoding="utf-8")
    assert adapter.iter_source_files(tmp_path) == [Path("index.js")]

    patch = adapter.apply_codemods(tmp_path, Path("index.js"), task_id="js-1")
    assert patch is not None
    assert '+import fs from "fs";' in patch.diff


def test_react_tsx_a11y_and_perf_findings() -> None:
    adapter = JsTsAdapter()
    chunks = adapter.extract_chunks(
        Path("CardList.tsx"), (FIXTURES / "react_ui" / "CardList.tsx").read_bytes()
    )
    assert any(c.symbol == "CardList.CardList" for c in chunks)

    findings = adapter.analyze_static(FIXTURES / "react_ui")
    evidences = "\n".join(f.evidence for f in findings)
    assert "missing an alt attribute" in evidences
    assert "Clickable <div>" in evidences
    assert "missing a stable key prop" in evidences
