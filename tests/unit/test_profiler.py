"""Unit tests for sandboxed cProfile hotspot detection."""

from pathlib import Path

from refit.analysis import profile_repository
from refit.sandbox import DockerSandbox, SandboxConfig, SandboxResult


class _FakeProfileSandbox(DockerSandbox):
    def __init__(self, stdout: str) -> None:
        super().__init__(SandboxConfig(docker_command=["fake-docker"]))
        self._stdout = stdout

    def run(self, repo_path: Path, command: list[str]) -> SandboxResult:
        _ = (repo_path, command)
        return SandboxResult(exit_code=0, stdout=self._stdout, stderr="", duration_seconds=0.05)


def test_profile_repository_parses_hotspots_and_findings(tmp_path: Path) -> None:
    stdout = (
        '__REFIT_PROFILE_JSON__:[{"path": "perf_mod.py", "line": 1, '
        '"function": "count_matches", "ncalls": 10, "tottime": 0.45, "cumtime": 0.45}]\n'
    )
    hotspots, findings = profile_repository(
        tmp_path,
        _FakeProfileSandbox(stdout),
        entrypoint_code="import perf_mod",
    )
    assert len(hotspots) == 1
    assert hotspots[0].function == "count_matches"
    assert len(findings) == 1
    assert findings[0].kind == "hotspot"
    assert findings[0].path == Path("perf_mod.py")
