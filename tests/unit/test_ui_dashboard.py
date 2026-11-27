"""Unit tests for the upgraded FastAPI dashboard (diffs, citations, approvals, SVG)."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi.routing import APIRoute

from refit.models import Evidence, Patch, RunState, Task, TaskStatus, VerificationResult
from refit.report import generate_report, save_report
from refit.ui import create_app
from refit.ui.app import TaskDecisionRequest


def _endpoint_for(app: Any, path: str, method: str = "GET") -> Callable[..., Any]:
    for route in app.routes:
        if isinstance(route, APIRoute) and route.path == path and method in route.methods:
            return route.endpoint
    raise AssertionError(f"Route {method} {path!r} not found")


def test_dashboard_routes_approvals_svg_and_xss_escaping(tmp_path: Path) -> None:
    state_dir = tmp_path / ".refit"
    run_id = "<script>alert(1)</script>"
    state = RunState(
        run_id=run_id,
        repo_commit="deadbeef",
        tasks=[Task(id="t1", finding_ids=["f1"], risk="low", status=TaskStatus.PENDING)],
    )
    patches = {
        "t1": Patch(
            task_id="t1",
            diff="--- a/mod.py\n+++ b/mod.py\n-x\n+y\n",
            rationale="Fix deprecated call",
            citations=["library/datetime.md"],
            generator="codemod",
        )
    }
    verifications = {"t1": VerificationResult(passed=True, checks={"pytest": True})}
    evidence = {
        "t1": [
            Evidence(
                source="docs",
                version="3.13",
                locator="library/datetime.md",
                text="Use datetime.now(UTC)",
                score=0.9,
            )
        ]
    }
    report = generate_report(
        state,
        patches=patches,
        verifications=verifications,
        evidence_by_task=evidence,
    )
    save_report(report, state_dir)
    (state_dir / "evals.json").write_text(
        json.dumps(
            [{"system": "refit", "patch_acceptance_rate": 1.0, "median_speedup_ratio": 0.8}]
        ),
        encoding="utf-8",
    )

    app = create_app(state_dir=state_dir)
    assert _endpoint_for(app, "/api/health")() == {"status": "ok"}

    rep_json = _endpoint_for(app, "/api/reports")()
    assert rep_json["report"]["repo_commit"] == "deadbeef"
    assert _endpoint_for(app, "/api/runs/{run_id}")(run_id)["run_id"] == run_id

    detail = _endpoint_for(app, "/api/runs/{run_id}/tasks/{task_id}")(run_id, "t1")
    assert "Fix deprecated call" in detail["rationale"]
    assert detail["citations"] == ["library/datetime.md"]
    assert detail["evidence_items"][0]["locator"] == "library/datetime.md"

    decision = _endpoint_for(app, "/api/runs/{run_id}/tasks/{task_id}/decision", "POST")(
        run_id, "t1", TaskDecisionRequest(approved=True, note="LGTM")
    )
    assert decision["approved"] is True
    assert (state_dir / "approvals.json").exists()

    html_body = _endpoint_for(app, "/")()
    assert "<script>alert(1)</script>" not in html_body
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_body
    assert "<svg " in html_body
    assert "acc 100%" in html_body
