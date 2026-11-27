"""Run report generation (JSON and Markdown)."""

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from refit.models import Evidence, Patch, RunState, TaskStatus, VerificationResult


class TaskReportItem(BaseModel):
    """Per-task summary included in a RunReport."""

    task_id: str
    status: TaskStatus
    risk: str
    attempts: int
    generator: str = ""
    rationale: str = ""
    diff: str = ""
    citations: list[str] = Field(default_factory=list)
    evidence_items: list[dict[str, Any]] = Field(default_factory=list)
    passed: bool | None = None
    low_confidence: bool = False
    benchmark: dict[str, float] | None = None
    notes: str = ""


class RunReport(BaseModel):
    """Structured report explaining every accepted, rejected, and skipped task."""

    run_id: str
    repo_commit: str
    total_tasks: int
    accepted_count: int
    rejected_count: int
    skipped_count: int
    tokens_used: int
    cost: float
    tasks: list[TaskReportItem] = Field(default_factory=list)


def generate_report(
    state: RunState,
    *,
    patches: dict[str, Patch] | None = None,
    verifications: dict[str, VerificationResult] | None = None,
    evidence_by_task: dict[str, list[Evidence]] | None = None,
) -> RunReport:
    """Build a RunReport from RunState, patches, verification results, and evidence."""
    patch_map = patches or {}
    ver_map = verifications or {}
    ev_map = evidence_by_task or {}
    items: list[TaskReportItem] = []

    for task in state.tasks:
        patch = patch_map.get(task.id)
        ver = ver_map.get(task.id)
        ev_list = ev_map.get(task.id, [])
        low_conf = bool(ver is not None and ver.baseline_delta.get("low_confidence", False))
        notes = ""
        if ver is not None and "error" in ver.baseline_delta:
            notes = str(ver.baseline_delta["error"])
        elif low_conf:
            notes = "Low confidence: changed lines not covered by tests."

        items.append(
            TaskReportItem(
                task_id=task.id,
                status=task.status,
                risk=task.risk,
                attempts=state.attempts.get(task.id, 0),
                generator=patch.generator if patch is not None else "",
                rationale=patch.rationale if patch is not None else "",
                diff=patch.diff if patch is not None else "",
                citations=list(patch.citations) if patch is not None else [],
                evidence_items=[e.model_dump(mode="json") for e in ev_list],
                passed=ver.passed if ver is not None else None,
                low_confidence=low_conf,
                benchmark=ver.benchmark if ver is not None else None,
                notes=notes,
            )
        )

    return RunReport(
        run_id=state.run_id,
        repo_commit=state.repo_commit,
        total_tasks=len(state.tasks),
        accepted_count=sum(1 for t in state.tasks if t.status is TaskStatus.ACCEPTED),
        rejected_count=sum(1 for t in state.tasks if t.status is TaskStatus.REJECTED),
        skipped_count=sum(1 for t in state.tasks if t.status is TaskStatus.SKIPPED),
        tokens_used=state.tokens_used,
        cost=state.cost,
        tasks=items,
    )


def render_markdown_report(report: RunReport) -> str:
    """Render a RunReport as human-readable Markdown."""
    lines = [
        f"# Refit Run Report: `{report.run_id}`",
        "",
        f"- **Base commit:** `{report.repo_commit}`",
        f"- **Tasks:** {report.total_tasks} total "
        f"({report.accepted_count} accepted, {report.rejected_count} rejected, "
        f"{report.skipped_count} skipped)",
        f"- **Usage:** {report.tokens_used} tokens, ${report.cost:.4f}",
        "",
        "| Task | Status | Risk | Attempts | Generator | Passed | Notes |",
        "|---|---|---|---|---|---|---|",
    ]
    for item in report.tasks:
        passed_str = "-" if item.passed is None else ("yes" if item.passed else "no")
        lines.append(
            f"| `{item.task_id}` | {item.status.value} | {item.risk} | {item.attempts} "
            f"| {item.generator or '-'} | {passed_str} | {item.notes or '-'} |"
        )
    return "\n".join(lines) + "\n"


def save_report(report: RunReport, state_dir: Path) -> tuple[Path, Path]:
    """Write report.json and report.md into state_dir."""
    state_dir.mkdir(parents=True, exist_ok=True)
    json_path = state_dir / "report.json"
    md_path = state_dir / "report.md"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    return json_path, md_path
