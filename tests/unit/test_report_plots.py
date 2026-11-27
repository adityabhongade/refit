"""Unit tests for before/after SVG plot generators."""

from pathlib import Path

from evals.generate_plots import generate_all_plots


def test_generate_all_svg_plots(tmp_path: Path) -> None:
    paths = generate_all_plots(out_dir=tmp_path)
    assert len(paths) == 4
    for p in paths:
        assert p.exists()
        if p.suffix == ".svg":
            text = p.read_text(encoding="utf-8")
            assert text.startswith("<svg ")
            assert "</svg>" in text
