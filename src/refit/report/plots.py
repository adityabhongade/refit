"""Offline SVG plot generators for before/after Refit metrics, latency, and UI views."""

from __future__ import annotations

import html
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from evals.benchmark_suite import SystemEvalMetrics
    from evals.real_repo_bench import RealRepoBenchRow

_SVG_STYLE = (
    "width='100%' style='background:#0f172a;border-radius:10px;font-family:system-ui,sans-serif'"
)


def render_real_repos_before_after_svg(rows: list[RealRepoBenchRow]) -> str:
    """Render an SVG grouped bar chart of findings vs committed codemods per repo."""
    width = 680
    row_h = 56
    height = 68 + len(rows) * row_h
    max_val = max((max(r.findings_total, r.committed_patches, 1) for r in rows), default=1)
    bar_max_w = 340

    parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width} {height}' {_SVG_STYLE}>",
        "<text x='16' y='26' fill='#f8fafc' font-size='15' font-weight='bold'>"
        "Real GitHub Repos: Static Findings vs Committed Codemods (No LLM)</text>",
        "<rect x='16' y='36' width='12' height='10' fill='#f59e0b' rx='2'/>"
        "<text x='34' y='45' fill='#cbd5e1' font-size='11'>Static Findings</text>"
        "<rect x='140' y='36' width='12' height='10' fill='#22c55e' rx='2'/>"
        "<text x='158' y='45' fill='#cbd5e1' font-size='11'>Committed Codemods</text>",
    ]

    for idx, r in enumerate(rows):
        y = 66 + idx * row_h
        name = html.escape(r.name)
        fw = max(2, int((r.findings_total / max_val) * bar_max_w)) if r.findings_total else 0
        cw = max(2, int((r.committed_patches / max_val) * bar_max_w)) if r.committed_patches else 0
        parts.append(
            f"<text x='16' y='{y + 16}' fill='#e2e8f0' font-size='12'>{name}</text>"
            f"<rect x='230' y='{y + 2}' width='{fw}' height='14' fill='#f59e0b' rx='3'/>"
            f"<text x='{236 + fw}' y='{y + 13}' fill='#fde68a' font-size='11'>"
            f"{r.findings_total}</text>"
            f"<rect x='230' y='{y + 20}' width='{cw}' height='14' fill='#22c55e' rx='3'/>"
            f"<text x='{236 + cw}' y='{y + 31}' fill='#bbf7d0' font-size='11'>"
            f"{r.committed_patches} committed ({r.rejected_patches} rejected)</text>"
        )

    parts.append("</svg>")
    return "".join(parts)


def render_backend_latency_svg(
    *,
    label: str,
    before_ms: float,
    after_ms: float,
) -> str:
    """Render an SVG before/after backend/hotspot latency comparison chart."""
    width = 640
    height = 170
    max_ms = max(before_ms, after_ms, 0.001)
    bw = int((before_ms / max_ms) * 340)
    aw = max(4, int((after_ms / max_ms) * 340))
    speedup = ((before_ms - after_ms) / before_ms) * 100.0 if before_ms > 0 else 0.0
    safe_label = html.escape(label)

    return (
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width} {height}' {_SVG_STYLE}>"
        f"<text x='16' y='28' fill='#f8fafc' font-size='15' font-weight='bold'>"
        f"Before vs After Latency: {safe_label}</text>"
        f"<text x='16' y='48' fill='#38bdf8' font-size='12'>"
        f"Measured speedup: {speedup:.1f}% faster</text>"
        "<text x='16' y='82' fill='#fca5a5' font-size='12'>Before (Baseline)</text>"
        f"<rect x='160' y='68' width='{bw}' height='22' fill='#ef4444' rx='4'/>"
        f"<text x='{168 + bw}' y='84' fill='#fecaca' font-size='12'>{before_ms:.3f} ms</text>"
        "<text x='16' y='124' fill='#86efac' font-size='12'>After (Refit)</text>"
        f"<rect x='160' y='110' width='{aw}' height='22' fill='#22c55e' rx='4'/>"
        f"<text x='{168 + aw}' y='126' fill='#bbf7d0' font-size='12'>{after_ms:.3f} ms</text>"
        "</svg>"
    )


def render_eval_comparison_svg(metrics: list[SystemEvalMetrics]) -> str:
    """Render an SVG comparison chart across Refit, codemods_only, and single_llm_no_rag."""
    width = 680
    row_h = 64
    height = 70 + len(metrics) * row_h
    parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width} {height}' {_SVG_STYLE}>",
        "<text x='16' y='26' fill='#f8fafc' font-size='15' font-weight='bold'>"
        "Evaluation Comparison: Acceptance, Regression &amp; Recall@5</text>",
        "<rect x='16' y='36' width='10' height='10' fill='#22c55e' rx='2'/>"
        "<text x='32' y='45' fill='#cbd5e1' font-size='11'>Acceptance</text>"
        "<rect x='120' y='36' width='10' height='10' fill='#ef4444' rx='2'/>"
        "<text x='136' y='45' fill='#cbd5e1' font-size='11'>Regression</text>"
        "<rect x='224' y='36' width='10' height='10' fill='#38bdf8' rx='2'/>"
        "<text x='240' y='45' fill='#cbd5e1' font-size='11'>Recall@5</text>",
    ]

    for idx, m in enumerate(metrics):
        y = 68 + idx * row_h
        name = html.escape(m.system)
        aw = int(m.patch_acceptance_rate * 260)
        rw = int(m.regression_rate * 260)
        kw = int(m.retrieval_recall_at_5 * 260)
        parts.append(
            f"<text x='16' y='{y + 24}' fill='#e2e8f0' font-size='12'>{name}</text>"
            f"<rect x='180' y='{y}' width='{aw}' height='12' fill='#22c55e' rx='2'/>"
            f"<text x='{186 + aw}' y='{y + 10}' fill='#bbf7d0' font-size='10'>"
            f"{m.patch_acceptance_rate:.0%}</text>"
            f"<rect x='180' y='{y + 16}' width='{rw}' height='12' fill='#ef4444' rx='2'/>"
            f"<text x='{186 + rw}' y='{y + 26}' fill='#fecaca' font-size='10'>"
            f"{m.regression_rate:.0%}</text>"
            f"<rect x='180' y='{y + 32}' width='{kw}' height='12' fill='#38bdf8' rx='2'/>"
            f"<text x='{186 + kw}' y='{y + 42}' fill='#bae6fd' font-size='10'>"
            f"{m.retrieval_recall_at_5:.0%}</text>"
        )

    parts.append("</svg>")
    return "".join(parts)


def save_svg_plot(svg_content: str, out_path: Path) -> Path:
    """Write SVG plot content to disk and return out_path."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg_content, encoding="utf-8")
    return out_path
