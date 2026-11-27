"""Benchmark runner for real public GitHub repositories (safe static + codemod pass)."""

import argparse
import json
import tempfile
import time
from collections import Counter
from pathlib import Path

from pydantic import BaseModel

from refit.adapters import AdapterRegistry
from refit.models import Patch
from refit.optimize import clone_github_repo
from refit.transforms.patch_guard import PatchValidationError, validate_patch
from refit.verification import GitWorktreeManager

DATASET_PATH = Path(__file__).resolve().parent / "datasets" / "real_repos.json"


class RealRepoBenchRow(BaseModel):
    """Measured metrics for one real GitHub repository."""

    name: str
    category: str
    url: str
    stacks: list[str]
    files_indexed: int
    findings_total: int
    top_finding_kinds: dict[str, int]
    codemod_patches: int
    committed_patches: int = 0
    rejected_patches: int = 0
    branch: str = ""
    elapsed_seconds: float


def benchmark_repo_dir(
    *,
    name: str,
    category: str,
    url: str,
    repo_dir: Path,
    elapsed_clone_s: float = 0.0,
    apply_patches: bool = False,
) -> RealRepoBenchRow:
    """Run AdapterRegistry indexing, static analysis, and optional worktree codemod commits."""
    repo_dir = repo_dir.resolve()
    t0 = time.monotonic()
    registry = AdapterRegistry()
    adapters = registry.detect_adapters(repo_dir)
    stacks = [a.stack.value for a in adapters]

    files_indexed = 0
    findings_kinds: Counter[str] = Counter()
    codemod_patches = 0
    committed_patches = 0
    rejected_patches = 0
    findings_total = 0
    branch = ""

    wt_mgr = GitWorktreeManager()
    run_id = f"opt-{name}-{int(time.time())}"
    wt_dir = (repo_dir.parent / f".wt-{name}").resolve()

    if apply_patches and (repo_dir / ".git").exists():
        wt_mgr.cleanup(repo_dir, wt_dir)
        wt_mgr.create(repo_dir, run_id, wt_dir)
        target_dir = wt_dir
        branch = f"refit/{run_id}"
    else:
        target_dir = repo_dir

    try:
        for adapter in adapters:
            files = adapter.iter_source_files(target_dir)
            files_indexed += len(files)
            findings = adapter.analyze_static(target_dir)
            findings_total += len(findings)
            for f in findings:
                findings_kinds[f.kind] += 1

            generated: list[tuple[Path, Patch]] = []
            for rel_path in files:
                try:
                    patch = adapter.apply_codemods(
                        target_dir, rel_path, task_id=f"{name}-{rel_path.name}"
                    )
                except Exception:
                    patch = None
                if patch is not None:
                    codemod_patches += 1
                    generated.append((rel_path, patch))

            if apply_patches and generated and branch:
                for rel_path, patch in generated:
                    try:
                        validate_patch(
                            patch,
                            target_dir,
                            allowed_paths={rel_path.as_posix()},
                        )
                        wt_mgr.apply_and_commit(
                            target_dir,
                            patch,
                            f"refit({adapter.stack.value}): {patch.rationale}",
                            allowed_paths={rel_path.as_posix()},
                        )
                        if not adapter.parse_check(target_dir, [rel_path]):
                            rejected_patches += 1
                        else:
                            committed_patches += 1
                    except (PatchValidationError, Exception):
                        rejected_patches += 1
    finally:
        if apply_patches and (repo_dir / ".git").exists():
            wt_mgr.cleanup(repo_dir, wt_dir)

    elapsed = elapsed_clone_s + (time.monotonic() - t0)
    top_kinds = dict(findings_kinds.most_common(4))
    return RealRepoBenchRow(
        name=name,
        category=category,
        url=url,
        stacks=stacks,
        files_indexed=files_indexed,
        findings_total=findings_total,
        top_finding_kinds=top_kinds,
        codemod_patches=codemod_patches,
        committed_patches=committed_patches,
        rejected_patches=rejected_patches,
        branch=branch,
        elapsed_seconds=round(elapsed, 2),
    )


def run_real_repo_bench(
    *,
    dataset_path: Path = DATASET_PATH,
    limit: int | None = None,
    workdir: Path | None = None,
    apply_patches: bool = False,
) -> list[RealRepoBenchRow]:
    """Shallow-clone and benchmark (and optionally commit codemods on) real GitHub repos."""
    entries = json.loads(dataset_path.read_text(encoding="utf-8"))
    if limit is not None:
        entries = entries[:limit]

    rows: list[RealRepoBenchRow] = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        base_dir = workdir or Path(tmpdir)
        for entry in entries:
            name = str(entry["name"])
            category = str(entry["category"])
            url = str(entry["url"])
            dest = base_dir / name
            t0 = time.monotonic()
            if not dest.exists():
                clone_github_repo(url, dest)
            clone_s = time.monotonic() - t0
            rows.append(
                benchmark_repo_dir(
                    name=name,
                    category=category,
                    url=url,
                    repo_dir=dest,
                    elapsed_clone_s=clone_s,
                    apply_patches=apply_patches,
                )
            )
    return rows


def format_real_repo_table(rows: list[RealRepoBenchRow]) -> str:
    """Format RealRepoBenchRow list as a Markdown table."""
    header = (
        "| Repo | Category | Stacks | Files | Findings "
        "| Codemods | Committed | Rejected | Time (s) |"
    )
    lines = [
        header,
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r.name} | {r.category} | {','.join(r.stacks)} | {r.files_indexed} "
            f"| {r.findings_total} | {r.codemod_patches} | {r.committed_patches} "
            f"| {r.rejected_patches} | {r.elapsed_seconds:.2f} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark Refit on real GitHub repositories.")
    parser.add_argument("--limit", type=int, default=4, help="Number of repos to benchmark.")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply & commit valid deterministic codemods to refit/opt-<repo> worktree branches.",
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=None,
        help="Optional persistent directory for cloned repos (e.g. .refit/real_repos).",
    )
    args = parser.parse_args()
    results = run_real_repo_bench(
        limit=args.limit,
        workdir=args.workdir,
        apply_patches=args.apply,
    )
    print(format_real_repo_table(results))
