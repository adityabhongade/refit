"""Run report generation."""

from refit.report.generator import (
    RunReport,
    TaskReportItem,
    generate_report,
    render_markdown_report,
    save_report,
)
from refit.report.plots import (
    render_backend_latency_svg,
    render_eval_comparison_svg,
    render_real_repos_before_after_svg,
    save_svg_plot,
)

__all__ = [
    "RunReport",
    "TaskReportItem",
    "generate_report",
    "render_backend_latency_svg",
    "render_eval_comparison_svg",
    "render_markdown_report",
    "render_real_repos_before_after_svg",
    "save_report",
    "save_svg_plot",
]
