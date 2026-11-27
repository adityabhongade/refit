"""Unit tests for shared Refit data contracts."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from refit.models import (
    CodeChunk,
    Evidence,
    Finding,
    Patch,
    RunState,
    Task,
    TaskStatus,
    VerificationResult,
)


def test_task_status_values() -> None:
    assert {status.value for status in TaskStatus} == {
        "pending",
        "approved",
        "in_progress",
        "accepted",
        "rejected",
        "skipped",
    }


def test_models_round_trip() -> None:
    chunk = CodeChunk(
        id="c1",
        path=Path("pkg/mod.py"),
        symbol="pkg.mod.fn",
        start_line=1,
        end_line=5,
        content_hash="abc123",
        text="def fn(): pass",
    )
    finding = Finding(
        id="f1",
        kind="deprecated_api",
        path=Path("pkg/mod.py"),
        span=(1, 5),
        severity="medium",
        evidence="old_call()",
        source_tool="ruff",
    )
    task = Task(
        id="t1",
        finding_ids=[finding.id],
        depends_on=[],
        risk="low",
        status=TaskStatus.PENDING,
    )
    evidence = Evidence(
        source="python-docs",
        version="3.13",
        locator="library/asyncio.html",
        text="Use asyncio.run()",
        score=0.92,
    )
    patch = Patch(
        task_id=task.id,
        diff="--- a/pkg/mod.py\n+++ b/pkg/mod.py",
        rationale="Replace deprecated call",
        citations=[evidence.locator],
        generator="codemod",
    )
    verification = VerificationResult(
        passed=True,
        checks={"pytest": True, "ruff": True},
        baseline_delta={"tests_passed": 0},
        benchmark=None,
        logs_path=Path(".refit/logs/t1.log"),
    )
    state = RunState(
        run_id="run-001",
        repo_commit="deadbeef",
        tasks=[task],
        attempts={task.id: 1},
        tokens_used=0,
        cost=0.0,
    )

    assert chunk.symbol == "pkg.mod.fn"
    assert patch.citations == ["library/asyncio.html"]
    assert verification.passed is True
    assert state.tasks[0].status is TaskStatus.PENDING


def test_code_chunk_rejects_invalid_line_number() -> None:
    with pytest.raises(ValidationError):
        CodeChunk(
            id="c1",
            path=Path("pkg/mod.py"),
            symbol="fn",
            start_line=0,
            end_line=1,
            content_hash="abc",
            text="",
        )
