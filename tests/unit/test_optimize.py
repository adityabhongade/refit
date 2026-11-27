"""Unit tests for refit optimize <repo-url> (URL validation and offline flow)."""

import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from refit.cli import app
from refit.optimize import InvalidRepoUrlError, optimize_github_repo, validate_github_url
from refit.sandbox import DockerSandbox, SandboxConfig, SandboxResult


class _FakeSandbox(DockerSandbox):
    def __init__(self) -> None:
        super().__init__(SandboxConfig(docker_command=["fake-docker"]))

    def ensure_available(self) -> str:
        return "29.0"

    def run(self, repo_path: Path, command: list[str]) -> SandboxResult:
        _ = (repo_path, command)
        return SandboxResult(exit_code=0, stdout="ok", stderr="", duration_seconds=0.01)


def test_validate_github_url_accepts_https_and_rejects_unsafe() -> None:
    assert validate_github_url("https://github.com/octocat/Hello-World") == (
        "octocat",
        "Hello-World",
    )
    assert validate_github_url("https://github.com/octocat/Hello-World.git") == (
        "octocat",
        "Hello-World",
    )

    for bad in (
        "file:///etc/passwd",
        "http://github.com/octocat/repo",
        "ext::sh -c id",
        "https://github.com/../evil",
        "--upload-pack=evil",
    ):
        with pytest.raises(InvalidRepoUrlError):
            validate_github_url(bad)


def test_optimize_github_repo_offline_and_cli_error(tmp_path: Path) -> None:
    workdir = tmp_path / "work"
    clone_dir = workdir / "octocat__sample"
    clone_dir.mkdir(parents=True)
    (clone_dir / "app.py").write_text(
        "from datetime import datetime\n\ndef year() -> int:\n    return datetime.utcnow().year\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "-C", str(clone_dir), "init", "-b", "main"], check=True)
    subprocess.run(["git", "-C", str(clone_dir), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(clone_dir),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@local",
            "commit",
            "-m",
            "init",
        ],
        check=True,
    )

    summary = optimize_github_repo(
        "https://github.com/octocat/sample",
        workdir=workdir,
        sandbox=_FakeSandbox(),
    )
    assert summary.stacks == ["python"]
    assert summary.accepted_count == 1
    assert summary.branch == "refit/opt-octocat-sample"
    assert summary.report_path.exists()

    runner = CliRunner()
    bad_cli = runner.invoke(app, ["optimize", "file:///etc/passwd"])
    assert bad_cli.exit_code == 1
    assert "Only https://github.com" in bad_cli.output
