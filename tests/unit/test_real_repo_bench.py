"""Offline unit test for evals.real_repo_bench."""

import json
from pathlib import Path

from evals.real_repo_bench import DATASET_PATH, benchmark_repo_dir, format_real_repo_table


def test_real_repos_dataset_and_local_bench(tmp_path: Path) -> None:
    entries = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    assert len(entries) == 5

    repo = tmp_path / "sample"
    repo.mkdir()
    (repo / "app.py").write_text(
        "from datetime import datetime\n\ndef f() -> int:\n    return datetime.utcnow().year\n",
        encoding="utf-8",
    )
    row = benchmark_repo_dir(
        name="sample",
        category="Python",
        url="https://github.com/example/sample",
        repo_dir=repo,
    )
    assert row.stacks == ["python"]
    assert row.files_indexed == 1
    assert row.findings_total >= 1
    assert row.codemod_patches == 1
    table = format_real_repo_table([row])
    assert "sample" in table
