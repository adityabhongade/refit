"""Integration tests proving WSL Docker sandbox isolation (network & host FS blocked)."""

from pathlib import Path

import pytest

from refit.sandbox import DockerSandbox, SandboxConfig
from refit.verification import record_baseline

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "repos"


@pytest.fixture(scope="module")
def wsl_sandbox() -> DockerSandbox:
    sandbox = DockerSandbox(SandboxConfig.from_settings())
    sandbox.ensure_available()
    if not sandbox.image_exists():
        sandbox.build_image()
    return sandbox


@pytest.mark.integration
def test_sandbox_blocks_network_and_host_filesystem(
    wsl_sandbox: DockerSandbox,
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "probe.py").write_text("x = 1\n", encoding="utf-8")

    net_probe = wsl_sandbox.run(
        repo,
        [
            "python",
            "-c",
            (
                "import socket, sys; "
                "s = socket.socket(); s.settimeout(2); "
                "s.connect(('1.1.1.1', 53))"
            ),
        ],
    )
    assert net_probe.exit_code != 0

    fs_probe = wsl_sandbox.run(
        repo,
        [
            "python",
            "-c",
            (
                "import os, pathlib; "
                "assert os.getuid() == 65532; "
                "assert not pathlib.Path('/mnt/d/Refit/.env.my').exists(); "
                "pathlib.Path('/etc/refit_escape').write_text('x')"
            ),
        ],
    )
    assert fs_probe.exit_code != 0


@pytest.mark.integration
def test_baseline_pytest_runs_in_sandbox(
    wsl_sandbox: DockerSandbox,
    tmp_path: Path,
) -> None:
    result = record_baseline(
        FIXTURES / "seeded_issues",
        wsl_sandbox,
        logs_dir=tmp_path / "logs",
    )
    assert result.passed is True
    assert result.checks == {"pytest": True}
    assert result.logs_path is not None and result.logs_path.exists()
