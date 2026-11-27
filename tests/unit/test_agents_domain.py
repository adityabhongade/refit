"""Unit tests for framework-free Planner, Transformer, and Reviewer domain services."""

from pathlib import Path

import pytest

from refit.agents import PlannerOutput, ReviewerOutput, plan_tasks, review_patch, transform_task
from refit.agents.domain import PlannedTaskItem
from refit.llm import FakeLLMProvider
from refit.models import Evidence, Finding, Patch, Task, TaskStatus, VerificationResult
from refit.rag import CitationError
from refit.transforms import TransformerOutput


def test_reviewer_can_veto_but_never_overrule_failed_check() -> None:
    patch = Patch(
        task_id="t1",
        diff="--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x=1\n+x=2\n",
        rationale="test",
        citations=[],
        generator="codemod",
    )
    failed_ver = VerificationResult(passed=False, checks={"pytest": False})
    provider = FakeLLMProvider([ReviewerOutput(approved=True, reason="looks fine")])

    approved, reason, telemetry = review_patch(
        patch=patch,
        verification=failed_ver,
        provider=provider,
    )
    assert approved is False
    assert "cannot overrule" in reason
    assert telemetry is None
    assert provider.calls == []

    passed_ver = VerificationResult(passed=True, checks={"pytest": True})
    veto_provider = FakeLLMProvider([ReviewerOutput(approved=False, reason="scope creep")])
    approved2, reason2, _ = review_patch(
        patch=patch,
        verification=passed_ver,
        provider=veto_provider,
    )
    assert approved2 is False
    assert reason2 == "scope creep"


def test_transform_tries_codemod_before_llm_and_validates_citations(tmp_path: Path) -> None:
    (tmp_path / "mod.py").write_text(
        "from datetime import datetime\n"
        "def f() -> str:\n"
        "    return datetime.utcnow().isoformat()\n",
        encoding="utf-8",
    )
    finding = Finding(
        id="f1",
        kind="deprecated_api",
        path=Path("mod.py"),
        span=(3, 3),
        severity="medium",
        evidence="datetime.utcnow",
        source_tool="refit-ast",
    )
    task = Task(id="t1", finding_ids=["f1"], depends_on=[], risk="low", status=TaskStatus.PENDING)
    provider = FakeLLMProvider([])

    patch, telemetry = transform_task(
        repo_dir=tmp_path,
        task=task,
        findings_by_id={"f1": finding},
        evidence=[],
        provider=provider,
    )
    assert patch is not None
    assert patch.generator == "codemod"
    assert telemetry is None
    assert provider.calls == []

    (tmp_path / "other.py").write_text("x = old_api()\n", encoding="utf-8")
    f2 = Finding(
        id="f2",
        kind="custom",
        path=Path("other.py"),
        span=(1, 1),
        severity="low",
        evidence="old_api",
        source_tool="refit-ast",
    )
    t2 = Task(id="t2", finding_ids=["f2"], depends_on=[], risk="low")
    bad_llm = FakeLLMProvider(
        [
            TransformerOutput(
                sufficient_evidence=True,
                diff=(
                    "--- a/other.py\n+++ b/other.py\n@@ -1 +1 @@\n-x = old_api()\n+x = new_api()\n"
                ),
                rationale="update",
                citations=["nonexistent/doc.md"],
            )
        ]
    )
    with pytest.raises(CitationError):
        transform_task(
            repo_dir=tmp_path,
            task=t2,
            findings_by_id={"f2": f2},
            evidence=[
                Evidence(
                    source="docs", version="3.13", locator="real.md", text="use new_api", score=1.0
                )
            ],
            provider=bad_llm,
        )


def test_planner_with_fake_llm() -> None:
    finding = Finding(
        id="f1",
        kind="deprecated_api",
        path=Path("a.py"),
        span=(1, 1),
        severity="low",
        evidence="utcnow",
        source_tool="refit-ast",
    )
    provider = FakeLLMProvider(
        [PlannerOutput(tasks=[PlannedTaskItem(id="t1", finding_ids=["f1"], risk="low")])]
    )
    tasks, telemetry = plan_tasks([finding], provider=provider)
    assert len(tasks) == 1
    assert tasks[0].id == "t1"
    assert telemetry is not None
