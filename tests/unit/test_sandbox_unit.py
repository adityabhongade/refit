"""Offline unit tests for DockerSandbox command construction and fail-closed behavior."""

from pathlib import Path

import pytest

from refit.sandbox import (
    DockerSandbox,
    SandboxConfig,
    SandboxUnavailableError,
    to_container_host_path,
)


def test_wsl_path_translation() -> None:
    translated = to_container_host_path(Path("D:/Refit/tests"), ["wsl", "docker"])
    assert translated == "/mnt/d/Refit/tests"


def test_build_run_args_enforces_hardening_flags(tmp_path: Path) -> None:
    cfg = SandboxConfig(docker_command=["wsl", "docker"])
    sandbox = DockerSandbox(cfg)
    args = sandbox.build_run_args(tmp_path, ["python", "-m", "pytest"])

    assert args[:2] == ["wsl", "docker"]
    assert "--network" in args and args[args.index("--network") + 1] == "none"
    assert "--read-only" in args
    assert "--cap-drop" in args and args[args.index("--cap-drop") + 1] == "ALL"
    assert (
        "--security-opt" in args and args[args.index("--security-opt") + 1] == "no-new-privileges"
    )
    assert "--user" in args and args[args.index("--user") + 1] == "65532:65532"
    assert "/var/run/docker.sock" not in " ".join(args)


def test_sandbox_fails_closed_when_docker_missing(tmp_path: Path) -> None:
    cfg = SandboxConfig(docker_command=["definitely-not-a-real-docker-binary"])
    sandbox = DockerSandbox(cfg)

    with pytest.raises(SandboxUnavailableError):
        sandbox.ensure_available()

    with pytest.raises(SandboxUnavailableError):
        sandbox.run(tmp_path, ["python", "--version"])
