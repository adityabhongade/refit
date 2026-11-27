"""Shared Pydantic data contracts for Refit.

This module must not import any other Refit module.
"""

from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class TaskStatus(StrEnum):
    """Lifecycle status of a modernization or optimization task."""

    PENDING = "pending"
    APPROVED = "approved"
    IN_PROGRESS = "in_progress"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    SKIPPED = "skipped"


class CodeChunk(BaseModel):
    """Syntax-aware unit of source code extracted from a target repository."""

    id: str
    path: Path
    symbol: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    content_hash: str
    text: str


class Finding(BaseModel):
    """Issue or optimization opportunity reported by an analyzer."""

    id: str
    kind: str
    path: Path
    span: tuple[int, int]
    severity: str
    evidence: str
    source_tool: str


class Task(BaseModel):
    """Planned unit of work derived from one or more findings."""

    id: str
    finding_ids: list[str]
    depends_on: list[str] = Field(default_factory=list)
    risk: str
    status: TaskStatus = TaskStatus.PENDING


class Evidence(BaseModel):
    """Retrieved documentation or code evidence supporting a transformation."""

    source: str
    version: str
    locator: str
    text: str
    score: float


class Patch(BaseModel):
    """Candidate diff produced by a deterministic codemod or LLM."""

    task_id: str
    diff: str
    rationale: str
    citations: list[str] = Field(default_factory=list)
    generator: str


class VerificationResult(BaseModel):
    """Outcome of sandboxed verification against the recorded baseline."""

    passed: bool
    checks: dict[str, bool] = Field(default_factory=dict)
    baseline_delta: dict[str, Any] = Field(default_factory=dict)
    benchmark: dict[str, float] | None = None
    logs_path: Path | None = None


class RunState(BaseModel):
    """Checkpointed state for a Refit run."""

    run_id: str
    repo_commit: str
    tasks: list[Task] = Field(default_factory=list)
    attempts: dict[str, int] = Field(default_factory=dict)
    tokens_used: int = Field(default=0, ge=0)
    cost: float = Field(default=0.0, ge=0.0)
