"""Offline HTML + inline SVG dashboard renderer (no external CDN or JS build)."""

import html
import json
from typing import Any


def render_eval_svg_chart(evals: list[dict[str, Any]]) -> str:
    """Render an offline inline SVG bar chart comparing acceptance rate and speedup."""
    if not evals:
        return "<p class='muted'>No evaluation benchmark results recorded yet.</p>"

    width = 560
    bar_h = 22
    row_h = 56
    height = 36 + len(evals) * row_h
    rows: list[str] = []

    for idx, entry in enumerate(evals):
        y = 28 + idx * row_h
        name = html.escape(str(entry.get("system", "unknown")))
        acc = max(0.0, min(1.0, float(entry.get("patch_acceptance_rate", 0.0))))
        spd = max(0.0, min(1.0, float(entry.get("median_speedup_ratio", 0.0))))
        acc_w = int(acc * 260)
        spd_w = int(spd * 260)
        rows.append(
            f"<text x='8' y='{y + 14}' fill='#e2e8f0' font-size='12'>{name}</text>"
            f"<rect x='160' y='{y}' width='{acc_w}' height='{bar_h // 2}' fill='#22c55e' rx='3'/>"
            f"<text x='{166 + acc_w}' y='{y + 10}' fill='#94a3b8' font-size='10'>"
            f"acc {acc:.0%}</text>"
            f"<rect x='160' y='{y + 14}' width='{spd_w}' height='{bar_h // 2}' "
            f"fill='#38bdf8' rx='3'/>"
            f"<text x='{166 + spd_w}' y='{y + 24}' fill='#94a3b8' font-size='10'>"
            f"speedup {spd:.0%}</text>"
        )

    return (
        f"<svg viewBox='0 0 {width} {height}' width='100%' style='max-width:{width}px;"
        "background:#0f172a;border-radius:8px;border:1px solid #334155'>" + "".join(rows) + "</svg>"
    )


def render_dashboard_html(
    report: dict[str, Any] | None,
    evals: list[dict[str, Any]],
) -> str:
    """Render the interactive Refit dashboard HTML with strict XSS escaping."""
    if isinstance(report, dict):
        run_id = html.escape(str(report.get("run_id", "none")))
        accepted = int(report.get("accepted_count", 0))
        rejected = int(report.get("rejected_count", 0))
        skipped = int(report.get("skipped_count", 0))
        total = int(report.get("total_tasks", 0))
        tokens = int(report.get("tokens_used", 0))
        cost = float(report.get("cost", 0.0))
        tasks = report.get("tasks") or []
    else:
        run_id = "none"
        accepted = rejected = skipped = total = tokens = 0
        cost = 0.0
        tasks = []

    task_rows: list[str] = []
    for t in tasks:
        tid = html.escape(str(t.get("task_id", "")))
        status = html.escape(str(t.get("status", "pending")))
        gen = html.escape(str(t.get("generator", "-")))
        risk = html.escape(str(t.get("risk", "low")))
        task_rows.append(
            f"<tr data-task='{tid}'>"
            f"<td><code>{tid}</code></td>"
            f"<td><span class='badge'>{status}</span></td>"
            f"<td>{risk}</td>"
            f"<td>{gen}</td>"
            f"<td><button onclick=\"inspectTask('{tid}')\">Inspect</button> "
            f"<button onclick=\"decideTask('{tid}', true)\">Approve</button> "
            f"<button onclick=\"decideTask('{tid}', false)\">Reject</button></td>"
            f"</tr>"
        )

    safe_report_json = json.dumps(report or {}).replace("<", "\\u003c")
    svg_chart = render_eval_svg_chart(evals)

    empty_row = "<tr><td colspan='5' class='muted'>No tasks yet.</td></tr>"
    tbody_html = "".join(task_rows) or empty_row

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Refit Dashboard</title>
<style>
  body {{ font-family: system-ui, sans-serif; background: #020617; color: #e2e8f0; margin: 24px; }}
  .grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 12px;
    margin-bottom: 20px;
  }}
  .card {{ background: #0f172a; border: 1px solid #1e293b; border-radius: 8px; padding: 12px; }}
  table {{ width: 100%; border-collapse: collapse; margin-bottom: 20px; }}
  th, td {{ text-align: left; padding: 8px; border-bottom: 1px solid #1e293b; }}
  button {{
    background: #1e293b;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 4px;
    padding: 4px 8px;
    cursor: pointer;
  }}
  pre {{
    background: #0f172a;
    border: 1px solid #334155;
    padding: 12px;
    border-radius: 6px;
    overflow-x: auto;
  }}
  .badge {{ padding: 2px 6px; border-radius: 4px; background: #1e293b; font-size: 12px; }}
  .muted {{ color: #94a3b8; }}
</style>
</head>
<body>
  <h1>Refit Dashboard</h1>
  <p class="muted">Run: <code>{run_id}</code></p>
  <div class="grid">
    <div class="card"><div class="muted">Total Tasks</div><h2>{total}</h2></div>
    <div class="card"><div class="muted">Accepted</div><h2>{accepted}</h2></div>
    <div class="card"><div class="muted">Rejected</div><h2>{rejected}</h2></div>
    <div class="card"><div class="muted">Skipped</div><h2>{skipped}</h2></div>
    <div class="card"><div class="muted">Tokens / Cost</div><h2>{tokens} / ${cost:.4f}</h2></div>
  </div>
  <h2>Tasks &amp; Approval Controls</h2>
  <table>
    <thead><tr><th>Task</th><th>Status</th><th>Risk</th><th>Generator</th><th>Actions</th></tr></thead>
    <tbody>{tbody_html}</tbody>
  </table>
  <h2>Diff &amp; Citation Inspector</h2>
  <pre id="inspector">Select a task to inspect diff and retrieved RAG citations.</pre>
  <h2>Benchmark &amp; Cost Comparison</h2>
  {svg_chart}
  <script>
    const REPORT = {safe_report_json};
    function inspectTask(taskId) {{
      const item = (REPORT.tasks || []).find(t => t.task_id === taskId);
      const el = document.getElementById("inspector");
      if (!item) {{ el.textContent = "Task not found."; return; }}
      el.textContent = "Rationale: " + (item.rationale || "-") + "\\n"
        + "Citations: " + JSON.stringify(item.citations || []) + "\\n\\n"
        + (item.diff || "(no diff)");
    }}
    async function decideTask(taskId, approved) {{
      const r = encodeURIComponent(REPORT.run_id || "none");
      const t = encodeURIComponent(taskId);
      await fetch(`/api/runs/${{r}}/tasks/${{t}}/decision`, {{
        method: "POST",
        headers: {{"Content-Type": "application/json"}},
        body: JSON.stringify({{approved}})
      }});
      location.reload();
    }}
  </script>
</body>
</html>"""
