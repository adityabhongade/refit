"""FastAPI web dashboard for inspecting Refit runs, diffs, citations, and approvals."""

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from refit.ui.templates import render_dashboard_html


class TaskDecisionRequest(BaseModel):
    """Human approval or rejection payload for a single task."""

    approved: bool
    note: str = ""


def _read_json_if_exists(path: Path) -> dict[str, Any] | list[Any] | None:
    if not path.exists():
        return None
    data: dict[str, Any] | list[Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def create_app(state_dir: Path | None = None) -> FastAPI:
    """Create the FastAPI dashboard application."""
    target_state_dir = state_dir or Path(".refit")
    app = FastAPI(title="Refit Dashboard", version="0.1.0")

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/reports")
    def get_reports() -> dict[str, Any]:
        report = _read_json_if_exists(target_state_dir / "report.json")
        return {"report": report}

    @app.get("/api/evals")
    def get_evals() -> dict[str, Any]:
        evals = _read_json_if_exists(target_state_dir / "evals.json")
        return {"evals": evals or []}

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        report = _read_json_if_exists(target_state_dir / "report.json")
        if not isinstance(report, dict) or report.get("run_id") != run_id:
            raise HTTPException(status_code=404, detail="Run not found")
        return report

    @app.get("/api/runs/{run_id}/tasks/{task_id}")
    def get_task_detail(run_id: str, task_id: str) -> dict[str, Any]:
        report = _read_json_if_exists(target_state_dir / "report.json")
        if not isinstance(report, dict) or report.get("run_id") != run_id:
            raise HTTPException(status_code=404, detail="Run not found")
        for task in report.get("tasks") or []:
            if isinstance(task, dict) and task.get("task_id") == task_id:
                return task
        raise HTTPException(status_code=404, detail="Task not found")

    @app.post("/api/runs/{run_id}/tasks/{task_id}/decision")
    def decide_task(run_id: str, task_id: str, body: TaskDecisionRequest) -> dict[str, Any]:
        target_state_dir.mkdir(parents=True, exist_ok=True)
        approvals_path = target_state_dir / "approvals.json"
        raw = _read_json_if_exists(approvals_path)
        approvals: dict[str, Any] = raw if isinstance(raw, dict) else {}
        run_approvals = approvals.setdefault(run_id, {})
        run_approvals[task_id] = {"approved": body.approved, "note": body.note}
        approvals_path.write_text(json.dumps(approvals, indent=2), encoding="utf-8")

        report_path = target_state_dir / "report.json"
        report = _read_json_if_exists(report_path)
        if isinstance(report, dict) and report.get("run_id") == run_id:
            for task in report.get("tasks") or []:
                if isinstance(task, dict) and task.get("task_id") == task_id:
                    task["status"] = "approved" if body.approved else "rejected"
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        return {"run_id": run_id, "task_id": task_id, "approved": body.approved}

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        raw_report = _read_json_if_exists(target_state_dir / "report.json")
        report = raw_report if isinstance(raw_report, dict) else None
        raw_evals = _read_json_if_exists(target_state_dir / "evals.json")
        evals = raw_evals if isinstance(raw_evals, list) else []
        return render_dashboard_html(report, evals)

    return app
