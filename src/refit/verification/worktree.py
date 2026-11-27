"""Isolated git worktree management on refit/<run-id> branches (Safety Rule 5)."""

import subprocess
from pathlib import Path

from refit.models import Patch
from refit.transforms.patch_guard import validate_patch


class GitWorktreeError(RuntimeError):
    """Raised when a git worktree operation fails."""


def _run_git(cwd: Path, args: list[str], *, input_text: str | None = None) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        input=input_text,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise GitWorktreeError(f"git {' '.join(args)} failed: {detail}")
    return proc.stdout.strip()


class GitWorktreeManager:
    """Creates, commits to, and cleans up isolated refit/<run-id> git worktrees."""

    def head_commit(self, repo_path: Path) -> str:
        """Return the current HEAD commit SHA of repo_path."""
        return _run_git(repo_path, ["rev-parse", "HEAD"])

    def create(self, repo_path: Path, run_id: str, worktree_dir: Path) -> Path:
        """Create a git worktree on branch refit/<run-id> from HEAD."""
        branch = f"refit/{run_id}"
        worktree_dir.parent.mkdir(parents=True, exist_ok=True)
        _run_git(repo_path, ["worktree", "add", "-b", branch, str(worktree_dir), "HEAD"])
        return worktree_dir

    def apply_and_commit(
        self,
        worktree_dir: Path,
        patch: Patch,
        message: str,
        *,
        allowed_paths: set[str] | None = None,
        allow_protected: bool = False,
    ) -> str:
        """Validate, apply, stage, and commit patch inside worktree_dir."""
        rel_paths = validate_patch(
            patch,
            worktree_dir,
            allowed_paths=allowed_paths,
            allow_protected=allow_protected,
        )
        _run_git(worktree_dir, ["apply", "--check", "-"], input_text=patch.diff)
        _run_git(worktree_dir, ["apply", "-"], input_text=patch.diff)
        _run_git(worktree_dir, ["add", "--", *(p.as_posix() for p in rel_paths)])
        _run_git(
            worktree_dir,
            ["-c", "user.name=Refit", "-c", "user.email=refit@local", "commit", "-m", message],
        )
        return self.head_commit(worktree_dir)

    def cleanup(self, repo_path: Path, worktree_dir: Path) -> None:
        """Remove the temporary git worktree."""
        if worktree_dir.exists():
            _run_git(repo_path, ["worktree", "remove", "--force", str(worktree_dir)])
