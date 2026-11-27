"""Repeated before/after benchmark verification inside DockerSandbox."""

import json
import statistics
from pathlib import Path

from pydantic import BaseModel

from refit.sandbox import DockerSandbox

_BENCH_MARKER = "__REFIT_BENCH_JSON__:"


class BenchmarkResult(BaseModel):
    """Result of comparing baseline vs candidate performance and output equivalence."""

    accepted: bool
    outputs_match: bool
    baseline_median_ms: float
    candidate_median_ms: float
    speedup_ratio: float
    noise_floor_ratio: float
    reason: str
    baseline_samples_ms: list[float]
    candidate_samples_ms: list[float]


def _mad(samples: list[float], med: float) -> float:
    if len(samples) < 2:
        return 0.0
    return statistics.median(abs(x - med) for x in samples)


def evaluate_benchmark_samples(
    baseline_samples_ms: list[float],
    candidate_samples_ms: list[float],
    outputs_match: bool,
    *,
    min_speedup: float = 0.10,
) -> BenchmarkResult:
    """Decide whether candidate is >= min_speedup faster than baseline beyond noise."""
    if not baseline_samples_ms or not candidate_samples_ms:
        return BenchmarkResult(
            accepted=False,
            outputs_match=outputs_match,
            baseline_median_ms=0.0,
            candidate_median_ms=0.0,
            speedup_ratio=0.0,
            noise_floor_ratio=0.0,
            reason="Missing benchmark timing samples.",
            baseline_samples_ms=baseline_samples_ms,
            candidate_samples_ms=candidate_samples_ms,
        )

    base_med = statistics.median(baseline_samples_ms)
    cand_med = statistics.median(candidate_samples_ms)
    if base_med <= 0.0:
        return BenchmarkResult(
            accepted=False,
            outputs_match=outputs_match,
            baseline_median_ms=base_med,
            candidate_median_ms=cand_med,
            speedup_ratio=0.0,
            noise_floor_ratio=0.0,
            reason="Baseline median duration must be positive.",
            baseline_samples_ms=baseline_samples_ms,
            candidate_samples_ms=candidate_samples_ms,
        )

    speedup_ratio = (base_med - cand_med) / base_med
    noise_floor_ratio = (
        _mad(baseline_samples_ms, base_med) + _mad(candidate_samples_ms, cand_med)
    ) / base_med

    if not outputs_match:
        return BenchmarkResult(
            accepted=False,
            outputs_match=False,
            baseline_median_ms=base_med,
            candidate_median_ms=cand_med,
            speedup_ratio=speedup_ratio,
            noise_floor_ratio=noise_floor_ratio,
            reason="Candidate output differs from baseline output.",
            baseline_samples_ms=baseline_samples_ms,
            candidate_samples_ms=candidate_samples_ms,
        )

    if speedup_ratio < min_speedup:
        return BenchmarkResult(
            accepted=False,
            outputs_match=True,
            baseline_median_ms=base_med,
            candidate_median_ms=cand_med,
            speedup_ratio=speedup_ratio,
            noise_floor_ratio=noise_floor_ratio,
            reason=f"Median speedup {speedup_ratio:.1%} is below {min_speedup:.0%} threshold.",
            baseline_samples_ms=baseline_samples_ms,
            candidate_samples_ms=candidate_samples_ms,
        )

    if speedup_ratio <= noise_floor_ratio:
        return BenchmarkResult(
            accepted=False,
            outputs_match=True,
            baseline_median_ms=base_med,
            candidate_median_ms=cand_med,
            speedup_ratio=speedup_ratio,
            noise_floor_ratio=noise_floor_ratio,
            reason=(
                f"Speedup {speedup_ratio:.1%} does not exceed measurement noise "
                f"({noise_floor_ratio:.1%})."
            ),
            baseline_samples_ms=baseline_samples_ms,
            candidate_samples_ms=candidate_samples_ms,
        )

    return BenchmarkResult(
        accepted=True,
        outputs_match=True,
        baseline_median_ms=base_med,
        candidate_median_ms=cand_med,
        speedup_ratio=speedup_ratio,
        noise_floor_ratio=noise_floor_ratio,
        reason=f"Accepted: {speedup_ratio:.1%} median speedup (noise {noise_floor_ratio:.1%}).",
        baseline_samples_ms=baseline_samples_ms,
        candidate_samples_ms=candidate_samples_ms,
    )


def _build_bench_script(workload_expr: str, warmup: int, iterations: int) -> str:
    return (
        "import json, time\n"
        f"fn = lambda: ({workload_expr})\n"
        f"for _ in range({warmup}):\n"
        "    fn()\n"
        "samples = []\n"
        "outputs = []\n"
        f"for _ in range({iterations}):\n"
        "    t0 = time.perf_counter_ns()\n"
        "    out = fn()\n"
        "    t1 = time.perf_counter_ns()\n"
        "    samples.append((t1 - t0) / 1_000_000.0)\n"
        "    outputs.append(repr(out))\n"
        f"print('{_BENCH_MARKER}' + json.dumps({{'samples_ms': samples, 'outputs': outputs}}))\n"
    )


def _parse_bench_stdout(stdout: str) -> tuple[list[float], list[str]]:
    for line in stdout.splitlines():
        if line.startswith(_BENCH_MARKER):
            payload = json.loads(line[len(_BENCH_MARKER) :])
            samples = [float(x) for x in payload["samples_ms"]]
            outputs = [str(x) for x in payload["outputs"]]
            return samples, outputs
    raise RuntimeError("Benchmark harness did not emit timing output.")


def run_benchmark(
    baseline_dir: Path,
    candidate_dir: Path,
    sandbox: DockerSandbox,
    *,
    setup_code: str,
    workload_expr: str,
    warmup: int = 2,
    iterations: int = 7,
    min_speedup: float = 0.10,
) -> BenchmarkResult:
    """Run repeated before/after benchmarks inside DockerSandbox."""
    script = f"{setup_code}\n{_build_bench_script(workload_expr, warmup, iterations)}"
    base_res = sandbox.run(baseline_dir, ["python", "-c", script])
    if base_res.exit_code != 0 or base_res.timed_out:
        raise RuntimeError(f"Baseline benchmark failed: {base_res.stderr}")

    cand_res = sandbox.run(candidate_dir, ["python", "-c", script])
    if cand_res.exit_code != 0 or cand_res.timed_out:
        raise RuntimeError(f"Candidate benchmark failed: {cand_res.stderr}")

    base_samples, base_outputs = _parse_bench_stdout(base_res.stdout)
    cand_samples, cand_outputs = _parse_bench_stdout(cand_res.stdout)
    outputs_match = base_outputs == cand_outputs

    return evaluate_benchmark_samples(
        base_samples,
        cand_samples,
        outputs_match,
        min_speedup=min_speedup,
    )
