"""Sandboxed cProfile hotspot detection (never executes target code on host)."""

import json
from pathlib import Path

from pydantic import BaseModel

from refit.models import Finding
from refit.sandbox import DockerSandbox


class Hotspot(BaseModel):
    """Measured runtime hotspot inside a target repository."""

    path: Path
    function: str
    line: int
    cumtime_seconds: float
    tottime_seconds: float
    ncalls: int


_PROFILE_MARKER = "__REFIT_PROFILE_JSON__:"


def _build_profiler_script(entrypoint_code: str, top_n: int) -> str:
    return (
        "import cProfile, json, pstats\n"
        "pr = cProfile.Profile()\n"
        "pr.enable()\n"
        f"{entrypoint_code}\n"
        "pr.disable()\n"
        "ps = pstats.Stats(pr)\n"
        "rows = []\n"
        "for (filename, line, func), (cc, nc, tt, ct, _) in ps.stats.items():\n"
        "    if filename.startswith('/workspace/'):\n"
        "        rel = filename[len('/workspace/'):]\n"
        "        rows.append({'path': rel, 'line': int(line), 'function': str(func), "
        "'ncalls': int(nc), 'tottime': float(tt), 'cumtime': float(ct)})\n"
        "rows.sort(key=lambda r: r['cumtime'], reverse=True)\n"
        f"print('{_PROFILE_MARKER}' + json.dumps(rows[:{top_n}]))\n"
    )


def parse_profiler_output(stdout: str) -> list[Hotspot]:
    """Parse Hotspot entries from sandbox profiler stdout."""
    for line in stdout.splitlines():
        if line.startswith(_PROFILE_MARKER):
            raw = line[len(_PROFILE_MARKER) :]
            data = json.loads(raw)
            if not isinstance(data, list):
                return []
            return [
                Hotspot(
                    path=Path(str(item["path"])),
                    function=str(item["function"]),
                    line=max(1, int(item["line"])),
                    cumtime_seconds=float(item["cumtime"]),
                    tottime_seconds=float(item["tottime"]),
                    ncalls=int(item["ncalls"]),
                )
                for item in data
            ]
    return []


def profile_repository(
    repo_path: Path,
    sandbox: DockerSandbox,
    *,
    entrypoint_code: str,
    top_n: int = 5,
) -> tuple[list[Hotspot], list[Finding]]:
    """Profile entrypoint_code inside DockerSandbox and return Hotspots and Findings."""
    script = _build_profiler_script(entrypoint_code, top_n=top_n)
    res = sandbox.run(repo_path, ["python", "-c", script])
    if res.exit_code != 0 or res.timed_out:
        raise RuntimeError(f"Sandboxed profiling failed (exit={res.exit_code}): {res.stderr}")

    hotspots = parse_profiler_output(res.stdout)
    findings = [
        Finding(
            id=f"hotspot-{idx:03d}",
            kind="hotspot",
            path=h.path,
            span=(h.line, h.line),
            severity="medium",
            evidence=(
                f"Hotspot {h.function}(): cumtime={h.cumtime_seconds:.4f}s, "
                f"tottime={h.tottime_seconds:.4f}s, ncalls={h.ncalls}"
            ),
            source_tool="cProfile",
        )
        for idx, h in enumerate(hotspots, start=1)
    ]
    return hotspots, findings
