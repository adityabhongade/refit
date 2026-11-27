"""Unit tests for repeated benchmark acceptance criteria (>=10% speedup, noise, output)."""

from refit.verification import evaluate_benchmark_samples


def test_benchmark_accepts_clear_speedup_with_identical_outputs() -> None:
    res = evaluate_benchmark_samples(
        baseline_samples_ms=[100.0, 101.0, 99.0, 100.5, 100.2],
        candidate_samples_ms=[50.0, 50.5, 49.5, 50.2, 50.1],
        outputs_match=True,
    )
    assert res.accepted is True
    assert res.speedup_ratio >= 0.45


def test_benchmark_rejects_under_10_percent_and_noisy_and_mismatched() -> None:
    too_small = evaluate_benchmark_samples(
        baseline_samples_ms=[100.0, 100.0, 100.0],
        candidate_samples_ms=[95.0, 95.0, 95.0],
        outputs_match=True,
    )
    assert too_small.accepted is False

    noisy = evaluate_benchmark_samples(
        baseline_samples_ms=[100.0, 130.0, 70.0, 100.0, 130.0],
        candidate_samples_ms=[85.0, 115.0, 55.0, 85.0, 115.0],
        outputs_match=True,
    )
    assert noisy.accepted is False
    assert "noise" in noisy.reason

    mismatch = evaluate_benchmark_samples(
        baseline_samples_ms=[100.0, 100.0, 100.0],
        candidate_samples_ms=[20.0, 20.0, 20.0],
        outputs_match=False,
    )
    assert mismatch.accepted is False
    assert mismatch.outputs_match is False
