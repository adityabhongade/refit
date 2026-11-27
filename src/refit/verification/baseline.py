"""Baseline verification runner inside the isolated Docker sandbox."""

from pathlib import Path

from refit.models import VerificationResult
from refit.sandbox import DockerSandbox


def record_baseline(
    repo_path: Path,
    sandbox: DockerSandbox,
    logs_dir: Path | None = None,
) -> VerificationResult:
    """Run baseline pytest inside DockerSandbox and return VerificationResult."""
    result = sandbox.run(repo_path, ["python", "-m", "pytest", "-q"])

    logs_path: Path | None = None
    if logs_dir is not None:
        logs_dir.mkdir(parents=True, exist_ok=True)
        logs_path = logs_dir / "baseline.log"
        logs_path.write_text(
            f"exit_code={result.exit_code} timed_out={result.timed_out}\n"
            f"--- STDOUT ---\n{result.stdout}\n--- STDERR ---\n{result.stderr}\n",
            encoding="utf-8",
        )

    passed = result.exit_code == 0 and not result.timed_out
    return VerificationResult(
        passed=passed,
        checks={"pytest": passed},
        baseline_delta={"exit_code": result.exit_code},
        benchmark=None,
        logs_path=logs_path,
    )
