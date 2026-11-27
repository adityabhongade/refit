"""Safety tests for Phase 1 indexing (Safety Rules 1, 4, and 6)."""

import os
from pathlib import Path

import pytest

from refit.indexing import index_repository, iter_python_files
from refit.indexing.ignore import _is_within_root


def test_target_code_is_never_executed(tmp_path: Path) -> None:
    repo = tmp_path / "untrusted"
    repo.mkdir()
    marker = tmp_path / "pwned.txt"
    (repo / "evil.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('pwned')\n"
        "def harmless() -> int:\n    return 1\n",
        encoding="utf-8",
    )

    result = index_repository(repo, state_dir=tmp_path / "state")
    assert not marker.exists()
    assert any(c.symbol == "evil.harmless" for c in result.chunks)


def test_secret_and_env_files_are_excluded(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    (repo / ".env").write_text("SECRET=123\n", encoding="utf-8")
    (repo / ".env.my").write_text("API_KEY=xyz\n", encoding="utf-8")
    (repo / "id_rsa.key").write_text("PRIVATE KEY\n", encoding="utf-8")
    (repo / "secrets.py").write_text("TOKEN = 'secret'\n", encoding="utf-8")
    (repo / ".venv").mkdir()
    (repo / ".venv" / "ignored.py").write_text("y = 2\n", encoding="utf-8")

    files = iter_python_files(repo)
    assert files == [Path("app.py")]


def test_escaping_symlink_is_rejected(tmp_path: Path) -> None:
    outside = tmp_path / "outside.py"
    outside.write_text("def secret() -> int:\n    return 42\n", encoding="utf-8")

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "inside.py").write_text("def ok() -> int:\n    return 1\n", encoding="utf-8")
    link_path = repo / "escape.py"

    try:
        os.symlink(outside, link_path)
    except OSError as exc:
        pytest.skip(f"Symlink creation not permitted on this host: {exc}")

    files = iter_python_files(repo)
    assert files == [Path("inside.py")]


def test_is_within_root_rejects_outside_path(tmp_path: Path) -> None:
    root = (tmp_path / "repo").resolve()
    root.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("x = 1\n", encoding="utf-8")
    inside = root / "inside.py"
    inside.write_text("x = 1\n", encoding="utf-8")

    assert _is_within_root(inside, root) is True
    assert _is_within_root(outside, root) is False
    assert _is_within_root(root / "missing.py", root) is False
