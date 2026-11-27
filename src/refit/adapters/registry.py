"""Registry for discovering and selecting LanguageAdapters."""

from pathlib import Path

from refit.adapters.base import LanguageAdapter, StackKind
from refit.adapters.js_ts_adapter import JsTsAdapter
from refit.adapters.python_adapter import PythonAdapter
from refit.adapters.rust_adapter import RustAdapter


class AdapterRegistry:
    """Holds registered LanguageAdapters and detects active stacks in a repo."""

    def __init__(self, adapters: list[LanguageAdapter] | None = None) -> None:
        self._adapters: dict[StackKind, LanguageAdapter] = {}
        for adapter in adapters or [PythonAdapter(), JsTsAdapter(), RustAdapter()]:
            self.register(adapter)

    def register(self, adapter: LanguageAdapter) -> None:
        """Register or replace an adapter for its StackKind."""
        self._adapters[adapter.stack] = adapter

    def get(self, stack: StackKind) -> LanguageAdapter:
        """Return the adapter registered for stack."""
        return self._adapters[stack]

    def detect_adapters(self, repo_path: Path) -> list[LanguageAdapter]:
        """Return all registered adapters whose stack is detected in repo_path."""
        return [adapter for adapter in self._adapters.values() if adapter.detect(repo_path)]
