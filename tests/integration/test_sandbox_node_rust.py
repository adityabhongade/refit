"""Integration tests for Node 22 and Rust 1.84 WSL Docker sandboxes."""

from pathlib import Path

import pytest

from refit.adapters import JsTsAdapter, RustAdapter
from refit.sandbox import DockerSandbox, SandboxConfig

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "repos"


@pytest.mark.integration
def test_node22_sandbox_builds_and_runs_tsc(tmp_path: Path) -> None:
    spec = JsTsAdapter().sandbox_spec()
    cfg = SandboxConfig.from_settings().model_copy(update={"image": spec.image})
    sandbox = DockerSandbox(cfg)
    sandbox.ensure_available()
    if not sandbox.image_exists():
        sandbox.build_image(spec.dockerfile)

    repo = tmp_path / "ts_repo"
    repo.mkdir()
    (repo / "tsconfig.json").write_text(
        '{"compilerOptions": {"strict": true, "noEmit": true}}',
        encoding="utf-8",
    )
    (repo / "app.ts").write_text(
        "export function add(a: number, b: number): number { return a + b; }\n",
        encoding="utf-8",
    )

    res = sandbox.run(repo, ["tsc", "--noEmit"])
    assert res.exit_code == 0, res.stderr


@pytest.mark.integration
def test_rust1_sandbox_builds_and_runs_cargo_test(tmp_path: Path) -> None:
    spec = RustAdapter().sandbox_spec()
    cfg = SandboxConfig.from_settings().model_copy(update={"image": spec.image})
    sandbox = DockerSandbox(cfg)
    sandbox.ensure_available()
    if not sandbox.image_exists():
        sandbox.build_image(spec.dockerfile)

    repo = tmp_path / "rust_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "Cargo.toml").write_text(
        '[package]\nname = "smoke"\nversion = "0.1.0"\nedition = "2021"\n',
        encoding="utf-8",
    )
    (repo / "src" / "lib.rs").write_text(
        "pub fn add(a: i32, b: i32) -> i32 { a + b }\n"
        "#[cfg(test)] mod tests { use super::*; #[test] fn ok() { assert_eq!(add(1, 2), 3); } }\n",
        encoding="utf-8",
    )

    res = sandbox.run(repo, ["cargo", "test", "--offline"])
    assert res.exit_code == 0, res.stderr
