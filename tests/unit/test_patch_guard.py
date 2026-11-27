"""Unit tests for Safety Rule 4 patch validation."""

from pathlib import Path

import pytest

from refit.models import Patch
from refit.transforms import PatchValidationError, validate_patch


def _make_patch(rel_path: str) -> Patch:
    return Patch(
        task_id="t1",
        diff=f"--- a/{rel_path}\n+++ b/{rel_path}\n@@ -1 +1 @@\n-x = 1\n+x = 2\n",
        rationale="test",
        citations=[],
        generator="codemod",
    )


def test_patch_guard_rejects_traversal_and_out_of_scope(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")

    with pytest.raises(PatchValidationError, match="traversal"):
        validate_patch(_make_patch("../outside.py"), tmp_path)

    with pytest.raises(PatchValidationError, match="outside task scope"):
        validate_patch(_make_patch("other.py"), tmp_path, allowed_paths={"app.py"})


def test_patch_guard_rejects_protected_files_unless_approved(tmp_path: Path) -> None:
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_app.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("x = 1\n", encoding="utf-8")

    with pytest.raises(PatchValidationError, match="protected"):
        validate_patch(_make_patch("tests/test_app.py"), tmp_path)

    with pytest.raises(PatchValidationError, match="protected"):
        validate_patch(_make_patch("pyproject.toml"), tmp_path)

    paths = validate_patch(_make_patch("pyproject.toml"), tmp_path, allow_protected=True)
    assert paths == [Path("pyproject.toml")]
