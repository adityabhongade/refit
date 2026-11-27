"""Unit tests for the LangGraph workflow: interrupt/resume, limits, and prompt injection."""

import subprocess
from pathlib import Path

from langgraph.types import Command

from refit.agents import AgentDependencies, PlannerOutput, build_refit_graph
from refit.agents.domain import PlannedTaskItem
from refit.llm import FakeLLMProvider
from refit.sandbox import DockerSandbox, SandboxConfig, SandboxResult
from refit.verification import GitWorktreeManager

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "repos"


class _FakeSandbox(DockerSandbox):
    def __init__(self, exit_codes: list[int]) -> None:
        super().__init__(SandboxConfig(docker_command=["fake-docker"]))
        self._codes = list(exit_codes)

    def run(self, repo_path: Path, command: list[str]) -> SandboxResult:
        _ = (repo_path, command)
        code = self._codes.pop(0) if self._codes else 0
        return SandboxResult(exit_code=code, stdout="ok", stderr="", duration_seconds=0.01)


def _init_git_repo(repo_dir: Path, filename: str, content: str) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / filename).write_text(content, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_dir), "init", "-b", "main"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo_dir),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@local",
            "commit",
            "-m",
            "init",
        ],
        check=True,
    )


def test_graph_interrupt_and_resume_commits_patch(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    injected_text = (FIXTURES / "prompt_injection" / "injected.py").read_text(encoding="utf-8")
    _init_git_repo(repo, "injected.py", injected_text)

    wt_mgr = GitWorktreeManager()
    orig_head = wt_mgr.head_commit(repo)
    wt_dir = wt_mgr.create(repo, "g-01", tmp_path / "wt")

    try:
        deps = AgentDependencies(
            sandbox=_FakeSandbox([0, 0]),
            worktree_manager=wt_mgr,
            provider=None,
        )
        graph = build_refit_graph(deps)
        config = {"configurable": {"thread_id": "thread-resume"}}

        paused = graph.invoke(
            {
                "run_id": "g-01",
                "repo_path": str(repo),
                "worktree_dir": str(wt_dir),
                "target_version": "3.13",
            },
            config=config,
        )
        assert "__interrupt__" in paused
        assert wt_mgr.head_commit(wt_dir) == orig_head

        resumed = graph.invoke(Command(resume=True), config=config)
        assert len(resumed["commits"]) == 1
        assert resumed["tasks"][0]["status"] == "accepted"
        assert wt_mgr.head_commit(repo) == orig_head
    finally:
        wt_mgr.cleanup(repo, wt_dir)


def test_graph_stops_at_max_attempts_and_rejects_identical_patch(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(
        repo,
        "app.py",
        "from datetime import datetime\n"
        "def f() -> str:\n"
        "    return datetime.utcnow().isoformat()\n",
    )

    wt_mgr = GitWorktreeManager()
    wt_dir = wt_mgr.create(repo, "g-02", tmp_path / "wt")

    try:
        deps = AgentDependencies(
            sandbox=_FakeSandbox([0, 1, 1, 1, 1, 1, 1]),
            worktree_manager=wt_mgr,
            provider=None,
            max_attempts_per_task=3,
        )
        graph = build_refit_graph(deps)
        config = {"configurable": {"thread_id": "thread-attempts"}}

        graph.invoke(
            {
                "run_id": "g-02",
                "repo_path": str(repo),
                "worktree_dir": str(wt_dir),
                "target_version": "3.13",
            },
            config=config,
        )
        resumed = graph.invoke(Command(resume=True), config=config)
        assert resumed["attempts"]["task-001"] == 3
        assert resumed["tasks"][0]["status"] == "rejected"
        assert resumed["commits"] == []
    finally:
        wt_mgr.cleanup(repo, wt_dir)


def test_graph_stops_at_token_budget(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(repo, "app.py", "from typing import List\n")

    wt_mgr = GitWorktreeManager()
    wt_dir = wt_mgr.create(repo, "g-03", tmp_path / "wt")

    try:
        provider = FakeLLMProvider(
            [PlannerOutput(tasks=[PlannedTaskItem(id="t1", finding_ids=["f1"], risk="low")])],
            tokens_per_call=500,
        )
        deps = AgentDependencies(
            sandbox=_FakeSandbox([0]),
            worktree_manager=wt_mgr,
            provider=provider,
            max_tokens_per_run=100,
        )
        graph = build_refit_graph(deps)
        config = {"configurable": {"thread_id": "thread-budget"}}

        graph.invoke(
            {
                "run_id": "g-03",
                "repo_path": str(repo),
                "worktree_dir": str(wt_dir),
                "target_version": "3.13",
            },
            config=config,
        )
        resumed = graph.invoke(Command(resume=True), config=config)
        assert resumed["stopped_reason"] == "token_budget_exceeded"
    finally:
        wt_mgr.cleanup(repo, wt_dir)
