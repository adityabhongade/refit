"""Unit tests for Python LLM/inference and backend performance static rules."""

from pathlib import Path

from refit.adapters import PythonAdapter

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "repos"


def test_python_inference_and_backend_perf_findings() -> None:
    adapter = PythonAdapter(include_ruff=False, include_perf_rules=True)
    findings = adapter.analyze_static(FIXTURES / "python_inference")
    kinds = {f.kind for f in findings}

    assert "async_blocking_io" in kinds
    assert "missing_connection_pooling" in kinds
    assert "repeated_serialization_or_tokenization" in kinds
    assert "unbatched_inference_loop" in kinds
