"""Unit tests for RustAdapter."""

from pathlib import Path

from refit.adapters import AdapterRegistry, RustAdapter, StackKind

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "repos"


def test_rust_adapter_indexing_exclusions_and_static_findings(tmp_path: Path) -> None:
    registry = AdapterRegistry()
    detected = registry.detect_adapters(FIXTURES / "rust_crate")
    assert any(a.stack is StackKind.RUST for a in detected)

    adapter = RustAdapter()
    files = adapter.iter_source_files(FIXTURES / "rust_crate")
    assert files == [Path("src/lib.rs")]

    chunks = adapter.extract_chunks(
        Path("src/lib.rs"), (FIXTURES / "rust_crate" / "src/lib.rs").read_bytes()
    )
    assert any(c.symbol == "src::lib::dedup_strings" for c in chunks)

    _, edges = adapter.extract_dependencies(
        Path("src/lib.rs"), (FIXTURES / "rust_crate" / "src/lib.rs").read_bytes()
    )
    assert any("HashSet" in e.target for e in edges)

    findings = adapter.analyze_static(FIXTURES / "rust_crate")
    kinds = {f.kind for f in findings}
    assert "unnecessary_clone" in kinds
    assert "unnecessary_allocation" in kinds
    assert "panic_risk" in kinds

    (tmp_path / "target").mkdir()
    (tmp_path / "target" / "gen.rs").write_text("fn x() {}\n", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (tmp_path / "main.rs").write_text("fn main() {}\n", encoding="utf-8")
    assert adapter.iter_source_files(tmp_path) == [Path("main.rs")]
    assert adapter.sandbox_spec().image == "refit-sandbox:rust1"
