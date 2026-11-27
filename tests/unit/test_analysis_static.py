"""Unit tests for static analysis (Phase 3)."""

from pathlib import Path

from refit.analysis import analyze_repository

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "repos"


def test_analyze_finds_seeded_issues() -> None:
    findings = analyze_repository(FIXTURES / "seeded_issues", include_ruff=False)
    kinds = {f.kind for f in findings}

    assert "deprecated_api" in kinds
    assert "legacy_typing" in kinds
    assert "security_risk" in kinds


def test_analyze_never_executes_target_code(tmp_path: Path) -> None:
    repo = tmp_path / "evil_repo"
    repo.mkdir()
    marker = tmp_path / "executed.txt"
    (repo / "setup.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('boom')\n",
        encoding="utf-8",
    )

    findings = analyze_repository(repo, include_ruff=False)
    assert not marker.exists()
    assert any(f.kind == "legacy_packaging" for f in findings)
