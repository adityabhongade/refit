"""LangGraph multi-agent orchestration with checkpoint/resume and bounded loops."""

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from refit.agents.domain import plan_tasks, review_patch, transform_task
from refit.analysis import analyze_repository
from refit.llm import LLMProvider, LLMTelemetry
from refit.models import Evidence, Finding, Patch, Task, TaskStatus, VerificationResult
from refit.rag import RagStore, hybrid_retrieve
from refit.sandbox import DockerSandbox
from refit.verification import GitWorktreeManager, record_baseline, verify_patch


class RefitGraphState(TypedDict, total=False):
    """Typed LangGraph state for a Refit run."""

    run_id: str
    repo_path: str
    worktree_dir: str
    target_version: str
    findings: list[dict[str, Any]]
    tasks: list[dict[str, Any]]
    current_task_idx: int
    baseline: dict[str, Any]
    evidence: list[dict[str, Any]]
    current_patch: dict[str, Any] | None
    seen_patch_hashes: dict[str, list[str]]
    attempts: dict[str, int]
    failure_feedback: str
    verification: dict[str, Any] | None
    review_approved: bool
    review_reason: str
    tokens_used: int
    cost: float
    started_at: float
    approved: bool
    stopped_reason: str
    commits: list[str]


@dataclass
class AgentDependencies:
    """Injected services and limits for the Refit agent graph."""

    sandbox: DockerSandbox
    worktree_manager: GitWorktreeManager
    provider: LLMProvider | None = None
    rag_store: RagStore | None = None
    max_attempts_per_task: int = 3
    max_tokens_per_run: int = 200_000
    max_cost_per_run: float = 5.0
    max_wall_clock_seconds: int = 1800


def _budget_exceeded_reason(state: RefitGraphState, deps: AgentDependencies) -> str | None:
    if state.get("tokens_used", 0) >= deps.max_tokens_per_run:
        return "token_budget_exceeded"
    if state.get("cost", 0.0) >= deps.max_cost_per_run:
        return "cost_budget_exceeded"
    started_at = state.get("started_at", time.monotonic())
    if time.monotonic() - started_at >= deps.max_wall_clock_seconds:
        return "wall_clock_budget_exceeded"
    return None


def _add_telemetry(
    state: RefitGraphState,
    telemetry: LLMTelemetry | None,
) -> tuple[int, float]:
    tokens = state.get("tokens_used", 0)
    cost = state.get("cost", 0.0)
    if telemetry is not None:
        tokens += telemetry.tokens_used
        cost += telemetry.cost
    return tokens, cost


def build_refit_graph(
    deps: AgentDependencies,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> Any:
    """Compile the Refit LangGraph StateGraph with checkpointing and approval interrupt."""

    def analyze_node(state: RefitGraphState) -> RefitGraphState:
        repo_path = Path(state["repo_path"])
        findings = analyze_repository(repo_path, include_ruff=False)
        baseline = record_baseline(repo_path, deps.sandbox)
        return {
            "started_at": state.get("started_at", time.monotonic()),
            "findings": [f.model_dump(mode="json") for f in findings],
            "baseline": baseline.model_dump(mode="json"),
            "current_task_idx": 0,
            "attempts": state.get("attempts", {}),
            "seen_patch_hashes": state.get("seen_patch_hashes", {}),
            "commits": state.get("commits", []),
        }

    def plan_node(state: RefitGraphState) -> RefitGraphState:
        findings = [Finding.model_validate(item) for item in state.get("findings", [])]
        tasks, telemetry = plan_tasks(findings, provider=deps.provider)
        tokens, cost = _add_telemetry(state, telemetry)
        return {
            "tasks": [t.model_dump(mode="json") for t in tasks],
            "tokens_used": tokens,
            "cost": cost,
        }

    def approval_node(state: RefitGraphState) -> RefitGraphState:
        tasks = [Task.model_validate(t) for t in state.get("tasks", [])]
        decision = interrupt({"run_id": state["run_id"], "tasks": [t.id for t in tasks]})
        approved = bool(decision)
        new_status = TaskStatus.APPROVED if approved else TaskStatus.SKIPPED
        updated = [
            t.model_copy(update={"status": new_status}).model_dump(mode="json") for t in tasks
        ]
        return {
            "approved": approved,
            "tasks": updated,
            "stopped_reason": "" if approved else "user_rejected_plan",
        }

    def retrieve_node(state: RefitGraphState) -> RefitGraphState:
        idx = state.get("current_task_idx", 0)
        tasks = [Task.model_validate(t) for t in state.get("tasks", [])]
        if idx >= len(tasks) or deps.rag_store is None:
            return {"evidence": []}
        task = tasks[idx]
        findings = {f["id"]: Finding.model_validate(f) for f in state.get("findings", [])}
        query = (
            " ".join(findings[fid].evidence for fid in task.finding_ids if fid in findings)
            or task.id
        )
        ev = hybrid_retrieve(
            deps.rag_store,
            query,
            target_version=state.get("target_version"),
            top_k=5,
        )
        return {"evidence": [item.model_dump(mode="json") for item in ev]}

    def transform_node(state: RefitGraphState) -> RefitGraphState:
        reason = _budget_exceeded_reason(state, deps)
        if reason is not None:
            return {"stopped_reason": reason, "current_patch": None}

        idx = state.get("current_task_idx", 0)
        tasks = [Task.model_validate(t) for t in state.get("tasks", [])]
        task = tasks[idx]
        attempts = dict(state.get("attempts", {}))
        attempts[task.id] = attempts.get(task.id, 0) + 1

        findings = {f["id"]: Finding.model_validate(f) for f in state.get("findings", [])}
        evidence = [Evidence.model_validate(e) for e in state.get("evidence", [])]
        worktree_dir = Path(state["worktree_dir"])

        patch, telemetry = transform_task(
            repo_dir=worktree_dir,
            task=task,
            findings_by_id=findings,
            evidence=evidence,
            provider=deps.provider,
            failure_feedback=state.get("failure_feedback", ""),
        )
        tokens, cost = _add_telemetry(state, telemetry)
        return {
            "attempts": attempts,
            "current_patch": patch.model_dump(mode="json") if patch is not None else None,
            "tokens_used": tokens,
            "cost": cost,
        }

    def verify_node(state: RefitGraphState) -> RefitGraphState:
        idx = state.get("current_task_idx", 0)
        tasks = [Task.model_validate(t) for t in state.get("tasks", [])]
        task = tasks[idx]
        raw_patch = state.get("current_patch")
        if raw_patch is None:
            vr = VerificationResult(
                passed=False,
                checks={"patch_generated": False},
                baseline_delta={"error": "No patch generated."},
            )
            return {
                "verification": vr.model_dump(mode="json"),
                "failure_feedback": "No patch generated.",
            }

        patch = Patch.model_validate(raw_patch)
        patch_hash = hashlib.sha256(patch.diff.encode("utf-8")).hexdigest()
        seen_map = {k: list(v) for k, v in state.get("seen_patch_hashes", {}).items()}
        seen_for_task = seen_map.setdefault(task.id, [])
        if patch_hash in seen_for_task:
            vr = VerificationResult(
                passed=False,
                checks={"duplicate_patch": False},
                baseline_delta={"error": "Identical patch to an earlier attempt rejected."},
            )
            return {
                "verification": vr.model_dump(mode="json"),
                "failure_feedback": "Identical patch to an earlier attempt rejected.",
            }
        seen_for_task.append(patch_hash)

        findings = {f["id"]: Finding.model_validate(f) for f in state.get("findings", [])}
        allowed = {findings[fid].path.as_posix() for fid in task.finding_ids if fid in findings}
        baseline = VerificationResult.model_validate(state["baseline"])
        vr = verify_patch(
            Path(state["worktree_dir"]),
            patch,
            baseline,
            deps.sandbox,
            allowed_paths=allowed or None,
        )
        return {
            "seen_patch_hashes": seen_map,
            "verification": vr.model_dump(mode="json"),
            "failure_feedback": str(vr.baseline_delta.get("error", "")),
        }

    def review_node(state: RefitGraphState) -> RefitGraphState:
        raw_patch = state.get("current_patch")
        raw_ver = state.get("verification")
        if raw_patch is None or raw_ver is None:
            return {"review_approved": False, "review_reason": "No verified patch to review."}

        patch = Patch.model_validate(raw_patch)
        vr = VerificationResult.model_validate(raw_ver)
        approved, reason, telemetry = review_patch(
            patch=patch,
            verification=vr,
            provider=deps.provider,
        )
        tokens, cost = _add_telemetry(state, telemetry)
        return {
            "review_approved": approved,
            "review_reason": reason,
            "tokens_used": tokens,
            "cost": cost,
        }

    def commit_node(state: RefitGraphState) -> RefitGraphState:
        idx = state.get("current_task_idx", 0)
        tasks = [Task.model_validate(t) for t in state.get("tasks", [])]
        task = tasks[idx]
        patch = Patch.model_validate(state["current_patch"])
        findings = {f["id"]: Finding.model_validate(f) for f in state.get("findings", [])}
        allowed = {findings[fid].path.as_posix() for fid in task.finding_ids if fid in findings}
        sha = deps.worktree_manager.apply_and_commit(
            Path(state["worktree_dir"]),
            patch,
            f"refit({task.id}): {patch.rationale}",
            allowed_paths=allowed or None,
        )
        tasks[idx] = task.model_copy(update={"status": TaskStatus.ACCEPTED})
        commits = [*state.get("commits", []), sha]
        return {
            "tasks": [t.model_dump(mode="json") for t in tasks],
            "commits": commits,
            "current_task_idx": idx + 1,
            "failure_feedback": "",
        }

    def reject_node(state: RefitGraphState) -> RefitGraphState:
        idx = state.get("current_task_idx", 0)
        tasks = [Task.model_validate(t) for t in state.get("tasks", [])]
        tasks[idx] = tasks[idx].model_copy(update={"status": TaskStatus.REJECTED})
        return {
            "tasks": [t.model_dump(mode="json") for t in tasks],
            "current_task_idx": idx + 1,
            "failure_feedback": "",
        }

    def route_after_approval(state: RefitGraphState) -> str:
        if not state.get("approved", False):
            return END
        if state.get("current_task_idx", 0) >= len(state.get("tasks", [])):
            return END
        return "retrieve"

    def route_after_transform(state: RefitGraphState) -> str:
        if state.get("stopped_reason"):
            return END
        return "verify"

    def route_after_review(state: RefitGraphState) -> str:
        vr = state.get("verification") or {}
        if state.get("review_approved", False) and vr.get("passed", False):
            return "commit"

        idx = state.get("current_task_idx", 0)
        tasks = state.get("tasks", [])
        task_id = str(tasks[idx]["id"])
        attempt = state.get("attempts", {}).get(task_id, 0)
        if attempt < deps.max_attempts_per_task and _budget_exceeded_reason(state, deps) is None:
            return "transform"
        return "reject"

    def route_after_task_done(state: RefitGraphState) -> str:
        if state.get("stopped_reason"):
            return END
        if state.get("current_task_idx", 0) >= len(state.get("tasks", [])):
            return END
        return "retrieve"

    graph = StateGraph(RefitGraphState)
    graph.add_node("analyze", analyze_node)
    graph.add_node("plan", plan_node)
    graph.add_node("approval", approval_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("transform", transform_node)
    graph.add_node("verify", verify_node)
    graph.add_node("review", review_node)
    graph.add_node("commit", commit_node)
    graph.add_node("reject", reject_node)

    graph.add_edge(START, "analyze")
    graph.add_edge("analyze", "plan")
    graph.add_edge("plan", "approval")
    graph.add_conditional_edges("approval", route_after_approval, ["retrieve", END])
    graph.add_edge("retrieve", "transform")
    graph.add_conditional_edges("transform", route_after_transform, ["verify", END])
    graph.add_edge("verify", "review")
    graph.add_conditional_edges("review", route_after_review, ["commit", "transform", "reject"])
    graph.add_conditional_edges("commit", route_after_task_done, ["retrieve", END])
    graph.add_conditional_edges("reject", route_after_task_done, ["retrieve", END])

    return graph.compile(checkpointer=checkpointer or InMemorySaver())
