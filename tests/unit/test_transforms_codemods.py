"""Unit tests for deterministic LibCST codemods."""

from pathlib import Path

from refit.transforms import apply_codemods


def test_apply_codemods_modernizes_utcnow_and_typing(tmp_path: Path) -> None:
    target = tmp_path / "mod.py"
    target.write_text(
        "from datetime import datetime\n"
        "from typing import Dict, List, Optional\n\n"
        "def fn(items: List[str], opt: Optional[int]) -> Dict[str, str]:\n"
        "    ts = datetime.utcnow().isoformat()\n"
        "    return {'ts': ts}\n",
        encoding="utf-8",
    )

    patch = apply_codemods(tmp_path, Path("mod.py"), task_id="t1")
    assert patch is not None
    assert patch.generator == "codemod"
    assert "-    ts = datetime.utcnow().isoformat()" in patch.diff
    assert "+    ts = datetime.now(UTC).isoformat()" in patch.diff
    assert "+from datetime import datetime, UTC" in patch.diff
    assert "+def fn(items: list[str], opt: int | None) -> dict[str, str]:" in patch.diff


def test_apply_codemods_returns_none_when_clean(tmp_path: Path) -> None:
    (tmp_path / "clean.py").write_text("def ok(x: int) -> int:\n    return x\n", encoding="utf-8")
    assert apply_codemods(tmp_path, Path("clean.py"), task_id="t2") is None
