"""Unit tests for the Refit CLI."""

from pathlib import Path

from typer.testing import CliRunner

from refit.cli import app

runner = CliRunner()


def test_cli_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "index" in result.stdout
    assert "analyze" in result.stdout
    assert "plan" in result.stdout
    assert "apply" in result.stdout
    assert "report" in result.stdout


def test_cli_index(tmp_path: Path) -> None:
    (tmp_path / "mod.py").write_text("def hello() -> int:\n    return 1\n", encoding="utf-8")
    state_dir = tmp_path / ".state"
    result = runner.invoke(app, ["index", str(tmp_path), "--state-dir", str(state_dir)])
    assert result.exit_code == 0
    assert "Indexed 1 files" in result.stdout


def test_cli_analyze(tmp_path: Path) -> None:
    (tmp_path / "mod.py").write_text(
        "from datetime import datetime\ndatetime.utcnow()\n", encoding="utf-8"
    )
    result = runner.invoke(app, ["analyze", str(tmp_path)])
    assert result.exit_code == 0
    assert "Found " in result.stdout


def test_cli_plan(tmp_path: Path) -> None:
    (tmp_path / "mod.py").write_text(
        "from datetime import datetime\ndatetime.utcnow()\n", encoding="utf-8"
    )
    result = runner.invoke(app, ["plan", str(tmp_path)])
    assert result.exit_code == 0
    assert "Planned " in result.stdout
    assert (tmp_path / ".refit" / "plan.json").exists()


def test_cli_report_and_apply_missing_plan(tmp_path: Path) -> None:
    rep_res = runner.invoke(app, ["report", str(tmp_path)])
    assert rep_res.exit_code == 0
    assert "Report written" in rep_res.stdout
    assert (tmp_path / ".refit" / "report.md").exists()

    apply_res = runner.invoke(app, ["apply", str(tmp_path)])
    assert apply_res.exit_code == 1
    assert "Plan file not found" in apply_res.output
