"""Unit test for the one-command Phase 7 evaluation suite."""

from pathlib import Path

from evals.benchmark_suite import format_suite_table, run_suite


def test_benchmark_suite_produces_all_metrics(tmp_path: Path) -> None:
    out_file = tmp_path / "evals.json"
    results = run_suite(output_path=out_file, limit=4)

    assert [r.system for r in results] == ["refit", "codemods_only", "single_llm_no_rag"]
    assert results[0].patch_acceptance_rate == 1.0
    assert results[0].regression_rate == 0.0
    assert results[0].retrieval_recall_at_5 >= 0.8
    assert results[0].median_speedup_ratio >= 0.10
    assert results[1].patch_acceptance_rate < results[0].patch_acceptance_rate
    assert results[2].regression_rate > results[0].regression_rate
    assert out_file.exists()

    table = format_suite_table(results)
    assert "refit" in table
    assert "codemods_only" in table
    assert "single_llm_no_rag" in table
