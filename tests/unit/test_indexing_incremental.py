"""Unit tests for incremental indexing behavior."""

from pathlib import Path

from refit.indexing import index_repository


def test_incremental_reindex_skips_unchanged_and_tracks_changes(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    mod_a = repo / "a.py"
    mod_b = repo / "b.py"
    mod_a.write_text("def fa() -> int:\n    return 1\n", encoding="utf-8")
    mod_b.write_text("def fb() -> int:\n    return 2\n", encoding="utf-8")
    state_dir = tmp_path / "state"

    first = index_repository(repo, state_dir=state_dir)
    assert first.stats.files_total == 2
    assert first.stats.files_indexed == 2
    assert first.stats.files_skipped == 0

    second = index_repository(repo, state_dir=state_dir)
    assert second.stats.files_total == 2
    assert second.stats.files_indexed == 0
    assert second.stats.files_skipped == 2
    assert second.stats.files_removed == 0

    mod_a.write_text("def fa() -> int:\n    return 99\n", encoding="utf-8")
    mod_b.unlink()

    third = index_repository(repo, state_dir=state_dir)
    assert third.stats.files_total == 1
    assert third.stats.files_indexed == 1
    assert third.stats.files_skipped == 0
    assert third.stats.files_removed == 1
    assert {c.symbol for c in third.chunks} == {"a.fa"}
