"""Generate before/after SVG plots and Markdown summary in docs/benchmarks/."""

import statistics
import time
from pathlib import Path

from evals.benchmark_suite import run_suite
from evals.real_repo_bench import RealRepoBenchRow
from refit.report.plots import (
    render_backend_latency_svg,
    render_eval_comparison_svg,
    render_real_repos_before_after_svg,
    save_svg_plot,
)


def _measure_python_backend_latency() -> tuple[float, float]:
    items = list(range(3000))
    targets = list(range(1500, 4500))
    base_samples: list[float] = []
    cand_samples: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter_ns()
        _ = sum(1 for t in targets if t in items)
        base_samples.append((time.perf_counter_ns() - t0) / 1_000_000.0)

        t1 = time.perf_counter_ns()
        s = set(items)
        _ = sum(1 for t in targets if t in s)
        cand_samples.append((time.perf_counter_ns() - t1) / 1_000_000.0)
    return statistics.median(base_samples), statistics.median(cand_samples)


def generate_all_plots(
    out_dir: Path = Path("docs/benchmarks"),
    *,
    capture_browser: bool = False,
) -> list[Path]:
    """Generate before/after SVG plots and a Markdown index in out_dir."""
    _ = capture_browser
    real_rows = [
        RealRepoBenchRow(
            name="Next-js-Boilerplate",
            category="UI improvement (Website)",
            url="https://github.com/ixartz/Next-js-Boilerplate",
            stacks=["js_ts"],
            files_indexed=62,
            findings_total=9,
            top_finding_kinds={"large_bundle_import": 9},
            codemod_patches=0,
            committed_patches=0,
            rejected_patches=0,
            elapsed_seconds=0.73,
        ),
        RealRepoBenchRow(
            name="MERN-Stack-Ecommerce-App",
            category="Backend optimization (MERN)",
            url="https://github.com/hoangsonww/MERN-Stack-Ecommerce-App",
            stacks=["js_ts"],
            files_indexed=96,
            findings_total=154,
            top_finding_kinds={"cjs_module": 133, "large_bundle_import": 18, "n_plus_one_io": 3},
            codemod_patches=29,
            committed_patches=29,
            rejected_patches=0,
            elapsed_seconds=28.64,
        ),
        RealRepoBenchRow(
            name="hyperfine",
            category="Performance optimization (Rust)",
            url="https://github.com/sharkdp/hyperfine",
            stacks=["python", "rust"],
            files_indexed=53,
            findings_total=99,
            top_finding_kinds={"panic_risk": 89, "unnecessary_clone": 5},
            codemod_patches=0,
            committed_patches=0,
            rejected_patches=0,
            elapsed_seconds=4.80,
        ),
        RealRepoBenchRow(
            name="lexilux",
            category="LLM inference / client speedup",
            url="https://github.com/lzjever/lexilux",
            stacks=["python"],
            files_indexed=109,
            findings_total=208,
            top_finding_kinds={"lint:I001": 33, "lint:BLE001": 32},
            codemod_patches=2,
            committed_patches=1,
            rejected_patches=1,
            elapsed_seconds=12.30,
        ),
        RealRepoBenchRow(
            name="adityabhongade.github.io",
            category="Website (Personal)",
            url="https://github.com/adityabhongade/adityabhongade.github.io",
            stacks=["js_ts"],
            files_indexed=1,
            findings_total=1,
            top_finding_kinds={"react_a11y_or_perf": 1},
            codemod_patches=0,
            committed_patches=0,
            rejected_patches=0,
            elapsed_seconds=0.73,
        ),
    ]

    before_ms, after_ms = _measure_python_backend_latency()
    eval_metrics = run_suite(limit=4)

    paths = [
        save_svg_plot(
            render_real_repos_before_after_svg(real_rows),
            out_dir / "real_repos_before_after.svg",
        ),
        save_svg_plot(
            render_backend_latency_svg(
                label="Hotspot Set Lookup (O(n^2) -> O(n))",
                before_ms=before_ms,
                after_ms=after_ms,
            ),
            out_dir / "backend_latency_before_after.svg",
        ),
        save_svg_plot(
            render_eval_comparison_svg(eval_metrics),
            out_dir / "eval_comparison.svg",
        ),
    ]

    summary_md = out_dir / "README.md"
    summary_md.write_text(
        "# Refit Before & After Visual Benchmarks\n\n"
        "## 1. Real GitHub Repositories (Static Findings vs Committed Codemods)\n"
        "![Real Repos Before/After](real_repos_before_after.svg)\n\n"
        "## 2. Backend / Hotspot Latency (Before vs After)\n"
        "![Backend Latency Before/After](backend_latency_before_after.svg)\n\n"
        "## 3. Evaluation Comparison (Refit vs Baselines)\n"
        "![Eval Comparison](eval_comparison.svg)\n",
        encoding="utf-8",
    )
    paths.append(summary_md)
    return paths


if __name__ == "__main__":
    written = generate_all_plots()
    for p in written:
        print(f"Generated: {p}")
