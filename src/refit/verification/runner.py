"""Candidate patch verification against baseline inside DockerSandbox."""

import shutil
import subprocess
import tempfile
from pathlib import Path

from tree_sitter import Parser

from refit.indexing.parser import PY_LANGUAGE
from refit.models import Patch, VerificationResult
from refit.sandbox import DockerSandbox
from refit.transforms.patch_guard import PatchValidationError, validate_patch


def _parse_python_files(repo_dir: Path, rel_paths: list[Path]) -> bool:
    """Verify modified Python files parse cleanly with tree-sitter (no execution)."""
    parser = Parser(PY_LANGUAGE)
    for rel_path in rel_paths:
        if rel_path.suffix != ".py":
            continue
        full_path = repo_dir / rel_path
        if not full_path.exists():
            continue
        tree = parser.parse(full_path.read_bytes())
        if tree.root_node.has_error:
            return False
    return True


def _apply_diff_in_copy(candidate_dir: Path, diff_text: str) -> bool:
    proc = subprocess.run(
        ["git", "apply", "-"],
        cwd=candidate_dir,
        input=diff_text,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    return proc.returncode == 0


def verify_patch(
    repo_dir: Path,
    patch: Patch,
    baseline: VerificationResult,
    sandbox: DockerSandbox,
    *,
    allowed_paths: set[str] | None = None,
    allow_protected: bool = False,
    logs_dir: Path | None = None,
) -> VerificationResult:
    """Verify patch safety, syntax, and sandboxed pytest against baseline."""
    try:
        rel_paths = validate_patch(
            patch,
            repo_dir,
            allowed_paths=allowed_paths,
            allow_protected=allow_protected,
        )
    except PatchValidationError as exc:
        return VerificationResult(
            passed=False,
            checks={"patch_guard": False},
            baseline_delta={"error": str(exc)},
            benchmark=None,
            logs_path=None,
        )

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        candidate_dir = Path(tmpdir) / "candidate"
        shutil.copytree(repo_dir, candidate_dir, symlinks=False)

        if not _apply_diff_in_copy(candidate_dir, patch.diff):
            return VerificationResult(
                passed=False,
                checks={"patch_guard": True, "git_apply": False},
                baseline_delta={"error": "git apply failed"},
                benchmark=None,
                logs_path=None,
            )

        parses = _parse_python_files(candidate_dir, rel_paths)
        if not parses:
            return VerificationResult(
                passed=False,
                checks={"patch_guard": True, "parse": False},
                baseline_delta={"error": "syntax error in patched file"},
                benchmark=None,
                logs_path=None,
            )

        run_res = sandbox.run(candidate_dir, ["python", "-m", "pytest", "-q"])
        pytest_passed = run_res.exit_code == 0 and not run_res.timed_out
        flaky_detected = False

        if not pytest_passed and baseline.checks.get("pytest", False):
            rerun = sandbox.run(candidate_dir, ["python", "-m", "pytest", "-q"])
            if rerun.exit_code == 0 and not rerun.timed_out:
                flaky_detected = True

        logs_path: Path | None = None
        if logs_dir is not None:
            logs_dir.mkdir(parents=True, exist_ok=True)
            logs_path = logs_dir / f"{patch.task_id}.log"
            logs_path.write_text(
                f"exit_code={run_res.exit_code} timed_out={run_res.timed_out} "
                f"flaky={flaky_detected}\n"
                f"--- STDOUT ---\n{run_res.stdout}\n--- STDERR ---\n{run_res.stderr}\n",
                encoding="utf-8",
            )

        baseline_pytest_ok = baseline.checks.get("pytest", False)
        no_regression = (not baseline_pytest_ok) or pytest_passed
        passed = parses and no_regression and not flaky_detected

        return VerificationResult(
            passed=passed,
            checks={
                "patch_guard": True,
                "parse": parses,
                "pytest": pytest_passed,
            },
            baseline_delta={
                "flaky_tests_detected": flaky_detected,
                "exit_code": run_res.exit_code,
            },
            benchmark=None,
            logs_path=logs_path,
        )
