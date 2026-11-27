"""Unit tests for syntax-aware tree-sitter chunking."""

from pathlib import Path

from refit.indexing import extract_chunks, index_repository

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "repos"


def test_extract_chunks_from_simple_pkg(tmp_path: Path) -> None:
    result = index_repository(FIXTURES / "simple_pkg", state_dir=tmp_path / "state")
    symbols = {chunk.symbol for chunk in result.chunks}

    assert "pkg.math_ops.__module__" in symbols
    assert "pkg.math_ops.add" in symbols
    assert "pkg.math_ops.Calculator" in symbols
    assert "pkg.math_ops.Calculator.multiply" in symbols
    assert "pkg.app.run_calc" in symbols
    assert all(
        chunk.start_line >= 1 and chunk.end_line >= chunk.start_line for chunk in result.chunks
    )


def test_extract_chunks_handles_syntax_errors_gracefully(tmp_path: Path) -> None:
    broken_path = FIXTURES / "syntax_error" / "broken.py"
    chunks = extract_chunks(Path("broken.py"), broken_path.read_bytes())
    symbols = {c.symbol for c in chunks}
    assert "broken.still_valid" in symbols

    result = index_repository(FIXTURES / "syntax_error", state_dir=tmp_path / "state")
    all_symbols = {c.symbol for c in result.chunks}
    assert "ok.ok_fn" in all_symbols
