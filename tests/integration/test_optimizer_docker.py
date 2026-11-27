"""Integration test for Phase 6 profiling and >=10% benchmark in WSL Docker."""

import shutil
from pathlib import Path

import pytest

from refit.analysis import profile_repository
from refit.sandbox import DockerSandbox, SandboxConfig
from refit.verification import run_benchmark

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "repos"


@pytest.mark.integration
def test_profiler_and_benchmark_in_wsl_docker(tmp_path: Path) -> None:
    sandbox = DockerSandbox(SandboxConfig.from_settings())
    sandbox.ensure_available()
    if not sandbox.image_exists():
        sandbox.build_image()

    baseline_dir = tmp_path / "baseline"
    shutil.copytree(FIXTURES / "hotspot_perf", baseline_dir)

    hotspots, findings = profile_repository(
        baseline_dir,
        sandbox,
        entrypoint_code=(
            "from perf_mod import count_matches\n"
            "items = list(range(4000))\n"
            "targets = list(range(2000, 5000))\n"
            "count_matches(items, targets)\n"
        ),
    )
    assert any(h.function == "count_matches" for h in hotspots)
    assert any(f.kind == "hotspot" for f in findings)

    candidate_dir = tmp_path / "candidate"
    shutil.copytree(baseline_dir, candidate_dir)
    (candidate_dir / "perf_mod.py").write_text(
        "def count_matches(items: list[int], targets: list[int]) -> int:\n"
        "    item_set = set(items)\n"
        "    return sum(1 for target in targets if target in item_set)\n",
        encoding="utf-8",
    )

    bench = run_benchmark(
        baseline_dir,
        candidate_dir,
        sandbox,
        setup_code=(
            "from perf_mod import count_matches\n"
            "items = list(range(3000))\n"
            "targets = list(range(1500, 4500))\n"
        ),
        workload_expr="count_matches(items, targets)",
        warmup=1,
        iterations=5,
    )
    assert bench.outputs_match is True
    assert bench.accepted is True
    assert bench.speedup_ratio >= 0.10
