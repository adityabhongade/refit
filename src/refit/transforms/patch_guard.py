"""Safety Rule 4 patch validation: scope, path escape, symlinks, and protected files."""

from pathlib import Path, PurePosixPath

from refit.models import Patch

_PROTECTED_FILENAMES: frozenset[str] = frozenset(
    {
        "pyproject.toml",
        "setup.cfg",
        "mypy.ini",
        "ruff.toml",
        ".ruff.toml",
        ".pre-commit-config.yaml",
        ".gitlab-ci.yml",
        "package-lock.json",
        "pnpm-lock.yaml",
        "yarn.lock",
        "Cargo.lock",
        "uv.lock",
    }
)


class PatchValidationError(ValueError):
    """Raised when a patch violates Safety Rule 4."""


def extract_diff_paths(diff_text: str) -> list[str]:
    """Extract target file paths from a unified diff."""
    paths: list[str] = []
    for line in diff_text.splitlines():
        if line.startswith(("+++ ", "--- ")):
            raw = line[4:].split("\t", 1)[0].strip()
            if raw == "/dev/null":
                continue
            if raw.startswith(("a/", "b/")):
                raw = raw[2:]
            if raw not in paths:
                paths.append(raw)
    return paths


def _is_protected_path(rel_posix: str) -> bool:
    p = PurePosixPath(rel_posix)
    parts = p.parts
    if not parts:
        return True
    if parts[0] in ("tests", "test", ".github"):
        return True
    name = p.name
    return name in _PROTECTED_FILENAMES or (
        name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py"))
    )


def validate_patch(
    patch: Patch,
    repo_root: Path,
    *,
    allowed_paths: set[str] | None = None,
    allow_protected: bool = False,
) -> list[Path]:
    """Validate patch paths against Safety Rule 4 and return relative Paths."""
    if not patch.diff.strip():
        raise PatchValidationError("Patch diff is empty.")

    raw_paths = extract_diff_paths(patch.diff)
    if not raw_paths:
        raise PatchValidationError("Patch diff contains no file paths.")

    resolved_root = repo_root.resolve(strict=True)
    validated: list[Path] = []

    for raw in raw_paths:
        if "\\" in raw or raw.startswith("/") or ":" in raw:
            raise PatchValidationError(f"Unsafe path in diff: {raw!r}")
        posix = PurePosixPath(raw)
        if ".." in posix.parts:
            raise PatchValidationError(f"Path traversal rejected: {raw!r}")

        rel_path = Path(*posix.parts)
        candidate = resolved_root / rel_path

        # Check every existing parent/file for symlinks escaping repo_root
        check_path = candidate
        while check_path != resolved_root and check_path != check_path.parent:
            if check_path.exists() or check_path.is_symlink():
                try:
                    resolved_target = check_path.resolve(strict=True)
                except OSError as exc:
                    raise PatchValidationError(f"Broken symlink in path: {raw!r}") from exc
                if not resolved_target.is_relative_to(resolved_root):
                    raise PatchValidationError(f"Symlink escapes repo root: {raw!r}")
            check_path = check_path.parent

        rel_posix = rel_path.as_posix()
        if allowed_paths is not None and rel_posix not in allowed_paths:
            raise PatchValidationError(f"Patch touches path outside task scope: {rel_posix!r}")
        if not allow_protected and _is_protected_path(rel_posix):
            raise PatchValidationError(
                f"Patch modifies protected test/CI/config path without approval: {rel_posix!r}"
            )
        validated.append(rel_path)

    return validated
