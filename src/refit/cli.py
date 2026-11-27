"""Typer CLI entry point for Refit. Contains no business logic."""

import json
from pathlib import Path
from typing import Annotated

import typer

from refit.agents import plan_tasks
from refit.analysis import analyze_repository
from refit.config import get_settings
from refit.indexing import index_repository
from refit.models import RunState, Task, TaskStatus
from refit.optimize import InvalidRepoUrlError, optimize_github_repo
from refit.report import generate_report, save_report
from refit.sandbox import DockerSandbox, SandboxConfig, SandboxUnavailableError
from refit.transforms import apply_codemods
from refit.ui import create_app
from refit.verification import GitWorktreeManager, record_baseline, verify_patch

app = typer.Typer(
    name="refit",
    help="Agentic codebase modernizer and optimizer for Python repositories.",
    no_args_is_help=True,
)


@app.command()
def index(
    repo_path: Annotated[Path, typer.Argument(help="Path to the target Python repository.")],
    state_dir: Annotated[
        Path | None,
        typer.Option("--state-dir", help="Optional directory to store index state."),
    ] = None,
) -> None:
    """Index repository symbols and dependency graph."""
    result = index_repository(repo_path, state_dir=state_dir)
    s = result.stats
    typer.echo(
        f"Indexed {s.files_total} files "
        f"(updated={s.files_indexed}, skipped={s.files_skipped}, removed={s.files_removed}), "
        f"{s.chunks_total} chunks, {s.edges_total} edges."
    )


@app.command()
def analyze(
    repo_path: Annotated[Path, typer.Argument(help="Path to the target Python repository.")],
) -> None:
    """Run static analyzers and profiler on the target repository."""
    findings = analyze_repository(repo_path)
    typer.echo(f"Found {len(findings)} issues in {repo_path}.")
    for finding in findings:
        typer.echo(
            f"- [{finding.severity}] {finding.path.as_posix()}:{finding.span[0]} "
            f"({finding.kind}) {finding.evidence}"
        )


@app.command()
def plan(
    repo_path: Annotated[Path, typer.Argument(help="Path to the target Python repository.")],
    python_version: Annotated[
        str | None,
        typer.Option("--python", help="Target Python version (e.g. 3.13)."),
    ] = None,
) -> None:
    """Generate a prioritized modernization and optimization plan."""
    _ = python_version
    findings = analyze_repository(repo_path)
    tasks, _ = plan_tasks(findings)
    state_dir = repo_path.resolve() / get_settings().state_dir_name
    state_dir.mkdir(parents=True, exist_ok=True)
    plan_file = state_dir / "plan.json"
    plan_file.write_text(
        json.dumps([t.model_dump(mode="json") for t in tasks], indent=2),
        encoding="utf-8",
    )
    typer.echo(f"Planned {len(tasks)} tasks -> {plan_file}")


@app.command()
def apply(
    repo_path: Annotated[Path, typer.Argument(help="Path to the target Python repository.")],
    plan_path: Annotated[
        Path | None,
        typer.Option("--plan", help="Path to an approved plan JSON file."),
    ] = None,
) -> None:
    """Apply and verify planned patches in an isolated sandbox."""
    resolved_repo = repo_path.resolve(strict=True)
    state_dir = resolved_repo / get_settings().state_dir_name
    target_plan = plan_path or (state_dir / "plan.json")
    if not target_plan.exists():
        typer.echo(f"Plan file not found: {target_plan}. Run 'refit plan' first.", err=True)
        raise typer.Exit(code=1)

    raw_tasks = json.loads(target_plan.read_text(encoding="utf-8"))
    tasks = [Task.model_validate(item) for item in raw_tasks]
    findings = analyze_repository(resolved_repo)
    findings_by_id = {f.id: f for f in findings}

    sandbox = DockerSandbox(SandboxConfig.from_settings())
    wt_mgr = GitWorktreeManager()
    try:
        sandbox.ensure_available()
        baseline = record_baseline(resolved_repo, sandbox, logs_dir=state_dir / "logs")
    except SandboxUnavailableError as exc:
        typer.echo(f"Sandbox unavailable (fail closed): {exc}", err=True)
        raise typer.Exit(code=1) from exc

    run_id = "cli-run"
    wt_dir = wt_mgr.create(resolved_repo, run_id, state_dir / "worktrees" / run_id)
    updated_tasks: list[Task] = []
    try:
        for task in tasks:
            rel_paths = sorted(
                {findings_by_id[fid].path for fid in task.finding_ids if fid in findings_by_id}
            )
            patch = None
            for rel_path in rel_paths:
                patch = apply_codemods(wt_dir, rel_path, task_id=task.id)
                if patch is not None:
                    break
            if patch is None:
                updated_tasks.append(task.model_copy(update={"status": TaskStatus.SKIPPED}))
                continue
            vr = verify_patch(wt_dir, patch, baseline, sandbox, logs_dir=state_dir / "logs")
            if vr.passed:
                wt_mgr.apply_and_commit(wt_dir, patch, f"refit({task.id}): {patch.rationale}")
                updated_tasks.append(task.model_copy(update={"status": TaskStatus.ACCEPTED}))
            else:
                updated_tasks.append(task.model_copy(update={"status": TaskStatus.REJECTED}))
    finally:
        wt_mgr.cleanup(resolved_repo, wt_dir)

    run_state = RunState(
        run_id=run_id,
        repo_commit=wt_mgr.head_commit(resolved_repo),
        tasks=updated_tasks,
    )
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "run_state.json").write_text(run_state.model_dump_json(indent=2), encoding="utf-8")
    accepted = sum(1 for t in updated_tasks if t.status is TaskStatus.ACCEPTED)
    typer.echo(
        f"Applied plan: {accepted}/{len(updated_tasks)} tasks accepted on branch refit/{run_id}."
    )


@app.command()
def report(
    repo_path: Annotated[Path, typer.Argument(help="Path to the target Python repository.")],
) -> None:
    """Generate a summary report for the latest Refit run."""
    resolved_repo = repo_path.resolve(strict=True)
    state_dir = resolved_repo / get_settings().state_dir_name
    state_file = state_dir / "run_state.json"
    if state_file.exists():
        run_state = RunState.model_validate_json(state_file.read_text(encoding="utf-8"))
    else:
        run_state = RunState(run_id="empty", repo_commit="HEAD")

    rep = generate_report(run_state)
    json_path, md_path = save_report(rep, state_dir)
    typer.echo(f"Report written -> {md_path} ({json_path})")


@app.command()
def dashboard(
    repo_path: Annotated[Path, typer.Argument(help="Path to the target Python repository.")],
    host: Annotated[str, typer.Option(help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Bind port.")] = 8000,
) -> None:
    """Launch the FastAPI web dashboard for a Refit repository."""
    import uvicorn

    state_dir = repo_path.resolve(strict=True) / get_settings().state_dir_name
    uvicorn.run(create_app(state_dir=state_dir), host=host, port=port)


@app.command()
def optimize(
    repo_url: Annotated[
        str, typer.Argument(help="HTTPS GitHub URL (https://github.com/org/repo).")
    ],
    workdir: Annotated[
        Path | None,
        typer.Option("--workdir", help="Optional local directory to clone into."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Analyze and plan without running sandboxed edits."),
    ] = False,
) -> None:
    """Clone, analyze, optimize, verify, and report on a GitHub repository."""
    try:
        summary = optimize_github_repo(repo_url, workdir=workdir, dry_run=dry_run)
    except (InvalidRepoUrlError, SandboxUnavailableError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Optimized {summary.repo_url} (stacks={summary.stacks}, "
        f"findings={summary.findings_count}, "
        f"accepted={summary.accepted_count}/{summary.tasks_total}, "
        f"branch={summary.branch}) -> {summary.report_path}"
    )
