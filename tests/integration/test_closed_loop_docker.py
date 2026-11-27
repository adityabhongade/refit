"""Integration test for the Phase 4 closed loop using real WSL Docker and git worktree."""

import subprocess
from pathlib import Path

import pytest

from refit.models import Patch
from refit.sandbox import DockerSandbox, SandboxConfig
from refit.transforms import apply_codemods
from refit.verification import GitWorktreeManager, record_baseline, verify_patch


@pytest.mark.integration
def test_closed_loop_good_committed_breaking_rejected_in_docker(tmp_path: Path) -> None:
    sandbox = DockerSandbox(SandboxConfig.from_settings())
    sandbox.ensure_available()
    if not sandbox.image_exists():
        sandbox.build_image()

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text(
        "from datetime import UTC, datetime\n\n"
        "def get_year() -> int:\n"
        "    return datetime.utcnow().year\n",
        encoding="utf-8",
    )
    (repo / "test_app.py").write_text(
        "from app import get_year\n\ndef test_year() -> None:\n    assert get_year() >= 2024\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "-C", str(repo), "init", "-b", "main"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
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

    wt_mgr = GitWorktreeManager()
    orig_head = wt_mgr.head_commit(repo)
    wt_dir = wt_mgr.create(repo, "int-01", tmp_path / "wt")

    try:
        baseline = record_baseline(wt_dir, sandbox)
        assert baseline.passed is True

        good_patch = apply_codemods(wt_dir, Path("app.py"), task_id="good")
        assert good_patch is not None
        good_res = verify_patch(wt_dir, good_patch, baseline, sandbox)
        assert good_res.passed is True
        committed = wt_mgr.apply_and_commit(wt_dir, good_patch, "refit: modernize utcnow")
        assert committed != orig_head

        breaking_patch = Patch(
            task_id="bad",
            diff=(
                "--- a/app.py\n+++ b/app.py\n@@ -3,2 +3,2 @@\n"
                " def get_year() -> int:\n"
                "-    return datetime.now(UTC).year\n"
                "+    return 1999\n"
            ),
            rationale="breaking change",
            citations=[],
            generator="codemod",
        )
        bad_res = verify_patch(wt_dir, breaking_patch, baseline, sandbox)
        assert bad_res.passed is False
        assert wt_mgr.head_commit(wt_dir) == committed
        assert wt_mgr.head_commit(repo) == orig_head
    finally:
        wt_mgr.cleanup(repo, wt_dir)
