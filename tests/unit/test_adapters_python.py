"""Unit tests for LanguageAdapter, PythonAdapter, and AdapterRegistry."""

from pathlib import Path

from refit.adapters import AdapterRegistry, PythonAdapter, StackKind

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "repos"


def test_python_adapter_and_registry(tmp_path: Path) -> None:
    registry = AdapterRegistry()
    detected = registry.detect_adapters(FIXTURES / "simple_pkg")
    assert len(detected) == 1
    adapter = detected[0]
    assert adapter.stack is StackKind.PYTHON

    files = adapter.iter_source_files(FIXTURES / "simple_pkg")
    assert Path("pkg/app.py") in files

    chunks = adapter.extract_chunks(
        Path("pkg/app.py"), (FIXTURES / "simple_pkg" / "pkg/app.py").read_bytes()
    )
    assert any(c.symbol == "pkg.app.run_calc" for c in chunks)

    spec = adapter.sandbox_spec()
    assert spec.image == "refit-sandbox:py312"

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert registry.detect_adapters(empty_dir) == []
    assert isinstance(registry.get(StackKind.PYTHON), PythonAdapter)
