"""Framework-free Planner, Transformer, and Reviewer domain services."""

from collections import defaultdict
from pathlib import Path

from pydantic import BaseModel, Field

from refit.llm import LLMProvider, LLMTelemetry
from refit.models import Evidence, Finding, Patch, Task, TaskStatus, VerificationResult
from refit.prompts import delimit_untrusted, load_prompt
from refit.transforms import apply_codemods, generate_llm_patch


class PlannedTaskItem(BaseModel):
    """Task item returned by the Planner LLM."""

    id: str
    finding_ids: list[str]
    depends_on: list[str] = Field(default_factory=list)
    risk: str = "low"


class PlannerOutput(BaseModel):
    """Structured output schema for the Planner LLM call."""

    tasks: list[PlannedTaskItem] = Field(default_factory=list)


class ReviewerOutput(BaseModel):
    """Structured output schema for the Reviewer LLM call."""

    approved: bool
    reason: str = ""


def plan_tasks(
    findings: list[Finding],
    provider: LLMProvider | None = None,
) -> tuple[list[Task], LLMTelemetry | None]:
    """Group findings into prioritized Tasks (LLM-assisted or deterministic fallback)."""
    if not findings:
        return [], None

    if provider is not None:
        version, system_prompt = load_prompt("planner_v1")
        summary = "\n".join(
            f"{f.id} | {f.path.as_posix()}:{f.span[0]} | {f.kind} | {f.severity} | {f.evidence}"
            for f in findings
        )
        result = provider.complete_structured(
            system_prompt=system_prompt,
            user_prompt=delimit_untrusted("findings", summary),
            prompt_version=version,
            response_model=PlannerOutput,
        )
        tasks = [
            Task(
                id=item.id,
                finding_ids=item.finding_ids,
                depends_on=item.depends_on,
                risk=item.risk,
                status=TaskStatus.PENDING,
            )
            for item in result.output.tasks
        ]
        return tasks, result.telemetry

    by_path: dict[str, list[Finding]] = defaultdict(list)
    for finding in findings:
        by_path[finding.path.as_posix()].append(finding)

    tasks = []
    for idx, rel_posix in enumerate(sorted(by_path), start=1):
        group = by_path[rel_posix]
        risk = "high" if any(f.severity == "high" for f in group) else "low"
        tasks.append(
            Task(
                id=f"task-{idx:03d}",
                finding_ids=[f.id for f in group],
                depends_on=[],
                risk=risk,
                status=TaskStatus.PENDING,
            )
        )
    return tasks, None


def transform_task(
    *,
    repo_dir: Path,
    task: Task,
    findings_by_id: dict[str, Finding],
    evidence: list[Evidence],
    provider: LLMProvider | None = None,
    failure_feedback: str = "",
) -> tuple[Patch | None, LLMTelemetry | None]:
    """Produce a candidate Patch: try deterministic codemods first, then LLM."""
    target_paths = sorted(
        {findings_by_id[fid].path for fid in task.finding_ids if fid in findings_by_id}
    )

    for rel_path in target_paths:
        full_path = repo_dir / rel_path
        if full_path.exists() and full_path.suffix == ".py":
            codemod_patch = apply_codemods(repo_dir, rel_path, task_id=task.id)
            if codemod_patch is not None:
                return codemod_patch, None

    if provider is None or not target_paths:
        return None, None

    context_parts = []
    for rel_path in target_paths:
        full_path = repo_dir / rel_path
        if full_path.exists():
            context_parts.append(f"# File: {rel_path.as_posix()}\n{full_path.read_text('utf-8')}")

    return generate_llm_patch(
        provider=provider,
        task=task,
        code_context="\n\n".join(context_parts),
        evidence=evidence,
        failure_feedback=failure_feedback,
    )


def review_patch(
    *,
    patch: Patch,
    verification: VerificationResult,
    provider: LLMProvider | None = None,
) -> tuple[bool, str, LLMTelemetry | None]:
    """Review a verified patch. Reviewer can veto, but NEVER overrule a failed check."""
    if not verification.passed:
        return False, "Verification failed; reviewer cannot overrule failed checks.", None

    if provider is None:
        return True, "All deterministic checks passed.", None

    version, system_prompt = load_prompt("reviewer_v1")
    user_prompt = (
        f"Task: {patch.task_id}\n"
        f"Generator: {patch.generator}\n"
        f"Checks: {verification.checks}\n" + delimit_untrusted("patch_diff", patch.diff)
    )
    result = provider.complete_structured(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        prompt_version=version,
        response_model=ReviewerOutput,
    )
    return result.output.approved, result.output.reason, result.telemetry
