"""Safe GitHub repository cloning and end-to-end optimization workflow."""

import re
import subprocess
import tempfile
from pathlib import Path

from pydantic import BaseModel

from refit.adapters import AdapterRegistry
from refit.agents import plan_tasks
from refit.config import get_settings
from refit.models import Finding, Patch, RunState, Task, TaskStatus, VerificationResult
from refit.report import generate_report, save_report
from refit.sandbox import DockerSandbox, SandboxConfig
from refit.verification import GitWorktreeManager, record_baseline, verify_patch

_GITHUB_URL_RE = re.compile(
    r"^https://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?/?$"
)


class InvalidRepoUrlError(ValueError):
    """Raised when a target repository URL is not a valid HTTPS GitHub URL."""


class OptimizeSummary(BaseModel):
    """Summary returned by optimize_github_repo."""

    repo_url: str
    clone_dir: Path
    stacks: list[str]
    findings_count: int
    tasks_total: int
    accepted_count: int
    rejected_count: int
    branch: str
    report_path: Path


def validate_github_url(repo_url: str) -> tuple[str, str]:
    """Validate that repo_url is an HTTPS GitHub URL and return (owner, repo)."""
    match = _GITHUB_URL_RE.match(repo_url.strip())
    if match is None:
        raise InvalidRepoUrlError(
            f"Only https://github.com/<owner>/<repo> URLs are supported: {repo_url!r}"
        )
    owner, repo = match.group(1), match.group(2)
    if owner in (".", "..") or repo in (".", ".."):
        raise InvalidRepoUrlError(f"Unsafe GitHub owner/repo name: {repo_url!r}")
    return owner, repo


def clone_github_repo(repo_url: str, dest_dir: Path) -> Path:
    """Shallow-clone a validated GitHub repository with git hooks disabled."""
    validate_github_url(repo_url)
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "--config",
            "core.hooksPath=/dev/null",
            "--",
            repo_url,
            str(dest_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"git clone failed: {detail}")
    return dest_dir


def optimize_github_repo(
    repo_url: str,
    *,
    workdir: Path | None = None,
    dry_run: bool = False,
    sandbox: DockerSandbox | None = None,
) -> OptimizeSummary:
    """Clone a GitHub repository, analyze, plan, verify in sandbox, and report."""
    owner, repo_name = validate_github_url(repo_url)
    run_id = f"opt-{owner}-{repo_name}"
    base_dir = workdir or Path(tempfile.mkdtemp(prefix="refit-gh-"))
    clone_dir = base_dir / f"{owner}__{repo_name}"
    if not clone_dir.exists():
        clone_github_repo(repo_url, clone_dir)

    state_dir = clone_dir / get_settings().state_dir_name
    registry = AdapterRegistry()
    adapters = registry.detect_adapters(clone_dir)
    stacks = [a.stack.value for a in adapters]

    findings: list[Finding] = []
    for adapter in adapters:
        findings.extend(adapter.analyze_static(clone_dir))
    findings_by_id = {f.id: f for f in findings}

    tasks, _ = plan_tasks(findings)
    wt_mgr = GitWorktreeManager()
    repo_commit = wt_mgr.head_commit(clone_dir)

    updated_tasks: list[Task] = []
    patches: dict[str, Patch] = {}
    verifications: dict[str, VerificationResult] = {}

    if dry_run or not tasks:
        updated_tasks = [t.model_copy(update={"status": TaskStatus.SKIPPED}) for t in tasks]
    else:
        active_sandbox = sandbox or DockerSandbox(SandboxConfig.from_settings())
        active_sandbox.ensure_available()
        baseline = record_baseline(clone_dir, active_sandbox, logs_dir=state_dir / "logs")

        wt_dir = wt_mgr.create(clone_dir, run_id, state_dir / "worktrees" / run_id)
        try:
            for task in tasks:
                rel_paths = sorted(
                    {findings_by_id[fid].path for fid in task.finding_ids if fid in findings_by_id}
                )
                patch: Patch | None = None
                for adapter in adapters:
                    for rel_path in rel_paths:
                        patch = adapter.apply_codemods(wt_dir, rel_path, task_id=task.id)
                        if patch is not None:
                            break
                    if patch is not None:
                        break

                if patch is None:
                    updated_tasks.append(task.model_copy(update={"status": TaskStatus.SKIPPED}))
                    continue

                patches[task.id] = patch
                vr = verify_patch(
                    wt_dir,
                    patch,
                    baseline,
                    active_sandbox,
                    allowed_paths={p.as_posix() for p in rel_paths} or None,
                    logs_dir=state_dir / "logs",
                )
                verifications[task.id] = vr
                if vr.passed:
                    wt_mgr.apply_and_commit(
                        wt_dir,
                        patch,
                        f"refit({task.id}): {patch.rationale}",
                        allowed_paths={p.as_posix() for p in rel_paths} or None,
                    )
                    updated_tasks.append(task.model_copy(update={"status": TaskStatus.ACCEPTED}))
                else:
                    updated_tasks.append(task.model_copy(update={"status": TaskStatus.REJECTED}))
        finally:
            wt_mgr.cleanup(clone_dir, wt_dir)

    run_state = RunState(run_id=run_id, repo_commit=repo_commit, tasks=updated_tasks)
    rep = generate_report(run_state, patches=patches, verifications=verifications)
    _, md_path = save_report(rep, state_dir)

    return OptimizeSummary(
        repo_url=repo_url,
        clone_dir=clone_dir,
        stacks=stacks,
        findings_count=len(findings),
        tasks_total=len(updated_tasks),
        accepted_count=rep.accepted_count,
        rejected_count=rep.rejected_count,
        branch=f"refit/{run_id}",
        report_path=md_path,
    )
