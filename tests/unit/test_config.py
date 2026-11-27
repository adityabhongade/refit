"""Unit tests for RefitSettings."""

import pytest

from refit.config import get_settings


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "REFIT_LLM_PROVIDER",
        "REFIT_LLM_MODEL",
        "REFIT_MAX_ATTEMPTS_PER_TASK",
        "REFIT_LOG_LEVEL",
    ):
        monkeypatch.delenv(key, raising=False)

    settings = get_settings()
    assert settings.llm_provider == "openai_compatible"
    assert settings.max_attempts_per_task == 3
    assert settings.log_level == "INFO"


def test_settings_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REFIT_LLM_PROVIDER", "gemini")
    monkeypatch.setenv("REFIT_MAX_ATTEMPTS_PER_TASK", "2")

    settings = get_settings()
    assert settings.llm_provider == "gemini"
    assert settings.max_attempts_per_task == 2
