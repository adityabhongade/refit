"""Unit tests for RunReport generation and Markdown rendering."""

from pathlib import Path

from refit.models import Patch, RunState, Task, TaskStatus, VerificationResult
from refit.report import generate_report, render_markdown_report, save_report


def test_generate_and_save_report(tmp_path: Path) -> None:
    tasks = [
        Task(id="t1", finding_ids=["f1"], risk="low", status=TaskStatus.ACCEPTED),
        Task(id="t2", finding_ids=["f2"], risk="medium", status=TaskStatus.REJECTED),
    ]
    state = RunState(
        run_id="run-123",
        repo_commit="abc1234",
        tasks=tasks,
        attempts={"t1": 1, "t2": 3},
        tokens_used=250,
        cost=0.002,
    )
    patches = {
        "t1": Patch(
            task_id="t1",
            diff="--- a/a.py\n+++ b/a.py",
            rationale="Modernize utcnow",
            citations=["doc.md"],
            generator="codemod",
        )
    }
    verifications = {
        "t1": VerificationResult(passed=True, checks={"pytest": True}),
        "t2": VerificationResult(
            passed=False,
            checks={"pytest": False},
            baseline_delta={"error": "pytest failed"},
        ),
    }

    report = generate_report(state, patches=patches, verifications=verifications)
    assert report.accepted_count == 1
    assert report.rejected_count == 1

    md = render_markdown_report(report)
    assert "run-123" in md
    assert "Modernize utcnow" not in md  # table shows task id, status, generator, notes
    assert "pytest failed" in md

    json_path, md_path = save_report(report, tmp_path / ".refit")
    assert json_path.exists()
    assert md_path.exists()
