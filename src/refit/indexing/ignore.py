"""Safe repository file discovery for Refit indexing."""

import fnmatch
import os
from pathlib import Path

EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        "__pycache__",
        ".refit",
        "node_modules",
        "build",
        "dist",
    }
)

EXCLUDED_FILE_PATTERNS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*.crt",
    "*.der",
    "id_rsa*",
    "id_ed25519*",
    "credentials.json",
    "secrets.*",
    ".netrc",
    ".npmrc",
    ".pypirc",
)


def is_excluded_file(filename: str) -> bool:
    """Return True if filename matches a secret, key, or credential pattern."""
    lower = filename.lower()
    return any(fnmatch.fnmatch(lower, pattern) for pattern in EXCLUDED_FILE_PATTERNS)


def _is_within_root(candidate: Path, resolved_root: Path) -> bool:
    """Return True if candidate resolves inside resolved_root."""
    try:
        resolved = candidate.resolve(strict=True)
    except OSError:
        return False
    return resolved.is_relative_to(resolved_root)


def iter_python_files(repo_root: Path) -> list[Path]:
    """Return sorted relative paths to safe Python files inside repo_root.

    Excludes virtualenvs, VCS/cache directories, secret/credential files,
    and any symlink whose target escapes repo_root.
    """
    resolved_root = repo_root.resolve(strict=True)
    discovered: list[Path] = []

    for dirpath, dirnames, filenames in os.walk(resolved_root, followlinks=False):
        current_dir = Path(dirpath)
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            if dname in EXCLUDED_DIRS or dname.endswith(".egg-info"):
                continue
            candidate_dir = current_dir / dname
            if candidate_dir.is_symlink() and not _is_within_root(candidate_dir, resolved_root):
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            if is_excluded_file(fname) or not fname.endswith(".py"):
                continue
            candidate_file = current_dir / fname
            if not _is_within_root(candidate_file, resolved_root):
                continue
            discovered.append(candidate_file.relative_to(resolved_root))

    discovered.sort()
    return discovered
