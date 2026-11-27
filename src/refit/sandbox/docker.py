"""Isolated Docker sandbox for untrusted target-repository execution."""

import shlex
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from pydantic import BaseModel

from refit.config import RefitSettings, get_settings

SANDBOX_DOCKERFILE = """FROM python:3.12-slim
RUN pip install --no-cache-dir pytest && useradd -m -u 65532 -s /bin/sh refit
USER 65532:65532
WORKDIR /workspace
"""


class SandboxUnavailableError(RuntimeError):
    """Raised when Docker or another required sandbox control is unavailable."""


class SandboxConfig(BaseModel):
    """Configuration for the isolated Docker sandbox."""

    docker_command: list[str]
    image: str = "refit-sandbox:py312"
    cpus: str = "1.0"
    memory: str = "512m"
    pids_limit: int = 64
    timeout_seconds: int = 120
    user: str = "65532:65532"

    @classmethod
    def from_settings(cls, settings: RefitSettings | None = None) -> "SandboxConfig":
        """Build SandboxConfig from RefitSettings."""
        cfg = settings or get_settings()
        return cls(
            docker_command=shlex.split(cfg.docker_command),
            image=cfg.sandbox_image,
            cpus=cfg.sandbox_cpus,
            memory=cfg.sandbox_memory,
            pids_limit=cfg.sandbox_pids_limit,
            timeout_seconds=cfg.sandbox_timeout_seconds,
        )


class SandboxResult(BaseModel):
    """Outcome of executing a command inside the Docker sandbox."""

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    duration_seconds: float


def to_container_host_path(path: Path, docker_command: list[str]) -> str:
    """Translate a Windows path to a /mnt/<drive>/... path when using WSL Docker."""
    resolved = path.resolve()
    if docker_command and Path(docker_command[0]).name.lower().startswith("wsl"):
        drive = resolved.drive.rstrip(":").lower()
        if drive:
            rest = resolved.as_posix().split(":", 1)[1].lstrip("/")
            return f"/mnt/{drive}/{rest}"
    return str(resolved)


def _ignore_copy(_dir: str, names: list[str]) -> set[str]:
    ignored = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache", ".refit"}
    return {n for n in names if n in ignored or n.startswith(".env")}


class DockerSandbox:
    """Executes target-repo commands inside a locked-down Docker container."""

    def __init__(self, config: SandboxConfig | None = None) -> None:
        self.config = config or SandboxConfig.from_settings()

    def ensure_available(self) -> str:
        """Verify Docker daemon is reachable; fail closed if unavailable."""
        cmd = [*self.config.docker_command, "info", "--format", "{{.ServerVersion}}"]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=15)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SandboxUnavailableError(f"Docker sandbox unavailable: {exc}") from exc

        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()
            raise SandboxUnavailableError(f"Docker daemon unreachable: {detail}")
        return proc.stdout.strip()

    def image_exists(self) -> bool:
        """Return True if the configured sandbox image exists locally."""
        cmd = [*self.config.docker_command, "image", "inspect", self.config.image]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=15)
        except (OSError, subprocess.TimeoutExpired):
            return False
        return proc.returncode == 0

    def build_image(self, dockerfile: str | None = None) -> None:
        """Build the non-root sandbox image (separate build step with no secrets)."""
        self.ensure_available()
        cmd = [*self.config.docker_command, "build", "-t", self.config.image, "-"]
        proc = subprocess.run(
            cmd,
            input=dockerfile or SANDBOX_DOCKERFILE,
            capture_output=True,
            text=True,
            check=False,
            timeout=600,
        )
        if proc.returncode != 0:
            raise SandboxUnavailableError(
                f"Failed to build sandbox image {self.config.image}: {proc.stderr.strip()}"
            )

    def build_run_args(self, workspace_host_dir: Path, command: list[str]) -> list[str]:
        """Construct hardened docker run argument list (no network, read-only, non-root)."""
        mount_src = to_container_host_path(workspace_host_dir, self.config.docker_command)
        return [
            *self.config.docker_command,
            "run",
            "--rm",
            "--network",
            "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--user",
            self.config.user,
            "--cpus",
            self.config.cpus,
            "--memory",
            self.config.memory,
            "--pids-limit",
            str(self.config.pids_limit),
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=64m",
            "--tmpfs",
            "/home/refit:rw,noexec,nosuid,size=32m",
            "-e",
            "HOME=/home/refit",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-v",
            f"{mount_src}:/workspace:rw",
            "-w",
            "/workspace",
            self.config.image,
            *command,
        ]

    def run(self, repo_path: Path, command: list[str]) -> SandboxResult:
        """Copy repo_path to a disposable directory and run command in the sandbox."""
        self.ensure_available()
        if not self.image_exists():
            raise SandboxUnavailableError(
                f"Sandbox image '{self.config.image}' is not built; run build_image() first."
            )

        resolved_repo = repo_path.resolve(strict=True)
        start = time.monotonic()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            disposable_repo = Path(tmpdir) / "workspace"
            shutil.copytree(resolved_repo, disposable_repo, ignore=_ignore_copy, symlinks=False)
            args = self.build_run_args(disposable_repo, command)

            try:
                proc = subprocess.run(
                    args,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=self.config.timeout_seconds,
                )
                return SandboxResult(
                    exit_code=proc.returncode,
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                    timed_out=False,
                    duration_seconds=time.monotonic() - start,
                )
            except subprocess.TimeoutExpired as exc:
                stdout = exc.stdout.decode("utf-8", errors="replace") if exc.stdout else ""
                stderr = exc.stderr.decode("utf-8", errors="replace") if exc.stderr else ""
                return SandboxResult(
                    exit_code=124,
                    stdout=stdout,
                    stderr=stderr,
                    timed_out=True,
                    duration_seconds=time.monotonic() - start,
                )
