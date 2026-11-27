"""Verification, baseline comparison, git worktree, and benchmarks."""

from refit.verification.baseline import record_baseline
from refit.verification.benchmark import BenchmarkResult, evaluate_benchmark_samples, run_benchmark
from refit.verification.runner import verify_patch
from refit.verification.worktree import GitWorktreeError, GitWorktreeManager

__all__ = [
    "BenchmarkResult",
    "GitWorktreeError",
    "GitWorktreeManager",
    "evaluate_benchmark_samples",
    "record_baseline",
    "run_benchmark",
    "verify_patch",
]
