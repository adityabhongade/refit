"""Offline unit tests for the Phase 4 closed loop (verify + git worktree commit/reject)."""

import subprocess
from pathlib import Path

from refit.models import Patch, VerificationResult
from refit.sandbox import DockerSandbox, SandboxConfig, SandboxResult
from refit.transforms import apply_codemods
from refit.verification import GitWorktreeManager, verify_patch


class _SequenceSandbox(DockerSandbox):
    """Fake offline sandbox returning predetermined exit codes."""

    def __init__(self, exit_codes: list[int]) -> None:
        super().__init__(SandboxConfig(docker_command=["fake-docker"]))
        self._exit_codes = list(exit_codes)

    def run(self, repo_path: Path, command: list[str]) -> SandboxResult:
        _ = (repo_path, command)
        code = self._exit_codes.pop(0) if self._exit_codes else 0
        return SandboxResult(exit_code=code, stdout="ok", stderr="", duration_seconds=0.01)


def _init_git_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "mod.py").write_text(
        "from datetime import datetime\n\n"
        "def stamp() -> str:\n"
        "    return datetime.utcnow().isoformat()\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "-C", str(repo_dir), "init", "-b", "main"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo_dir),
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


def test_good_patch_committed_and_breaking_patch_rejected(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    wt_mgr = GitWorktreeManager()
    orig_head = wt_mgr.head_commit(repo)

    wt_dir = wt_mgr.create(repo, "run-01", tmp_path / "wt")
    try:
        baseline = VerificationResult(passed=True, checks={"pytest": True})
        good_patch = apply_codemods(wt_dir, Path("mod.py"), task_id="t-good")
        assert good_patch is not None

        good_res = verify_patch(wt_dir, good_patch, baseline, _SequenceSandbox([0]))
        assert good_res.passed is True
        new_commit = wt_mgr.apply_and_commit(wt_dir, good_patch, "refit: modernize utcnow")
        assert new_commit != orig_head
        assert wt_mgr.head_commit(repo) == orig_head

        breaking_patch = Patch(
            task_id="t-bad",
            diff=(
                "--- a/mod.py\n+++ b/mod.py\n@@ -3,2 +3,2 @@\n"
                " def stamp() -> str:\n"
                "-    return datetime.now(UTC).isoformat()\n"
                "+    return 1 / 0\n"
            ),
            rationale="deliberate failure",
            citations=[],
            generator="codemod",
        )
        bad_res = verify_patch(wt_dir, breaking_patch, baseline, _SequenceSandbox([1, 1]))
        assert bad_res.passed is False
        assert wt_mgr.head_commit(wt_dir) == new_commit
    finally:
        wt_mgr.cleanup(repo, wt_dir)


def test_flaky_test_is_detected_and_not_counted_as_proof(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    baseline = VerificationResult(passed=True, checks={"pytest": True})
    patch = apply_codemods(repo, Path("mod.py"), task_id="t-flaky")
    assert patch is not None

    res = verify_patch(repo, patch, baseline, _SequenceSandbox([1, 0]))
    assert res.passed is False
    assert res.baseline_delta["flaky_tests_detected"] is True
