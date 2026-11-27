"""Unit tests for LLMProvider, caching, retries, telemetry, and secret scanning."""

import json
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel

from refit.config import RefitSettings
from refit.llm import (
    FakeLLMProvider,
    LLMCache,
    LLMCallError,
    OpenAICompatibleProvider,
    SecretLeakError,
    assert_no_secrets,
    resolve_openai_compatible_config,
)
from refit.rag import OpenAICompatibleEmbedder


class _DemoSchema(BaseModel):
    answer: str


def test_secret_scanner_blocks_api_keys() -> None:
    with pytest.raises(SecretLeakError):
        assert_no_secrets("nvapi-1234567890abcdefghij1234567890")

    with pytest.raises(SecretLeakError):
        assert_no_secrets("sk-or-v1-abcdefghijklmnopqrstuvwxyz123456")

    assert_no_secrets("def hello() -> int: return 1")


def test_fake_provider_cache_and_secret_guard() -> None:
    cache = LLMCache()
    provider = FakeLLMProvider([_DemoSchema(answer="ok")], cache=cache)

    r1 = provider.complete_structured(
        system_prompt="sys",
        user_prompt="usr",
        prompt_version="v1",
        response_model=_DemoSchema,
    )
    assert r1.output.answer == "ok"
    assert r1.telemetry.cached is False
    assert r1.telemetry.tokens_used == 100

    r2 = provider.complete_structured(
        system_prompt="sys",
        user_prompt="usr",
        prompt_version="v1",
        response_model=_DemoSchema,
    )
    assert r2.output.answer == "ok"
    assert r2.telemetry.cached is True
    assert len(provider.calls) == 1

    with pytest.raises(SecretLeakError):
        provider.complete_structured(
            system_prompt="sys",
            user_prompt="token=gsk_abcdefghijklmnopqrstuvwxyz123456",
            prompt_version="v1",
            response_model=_DemoSchema,
        )


def test_openai_compatible_provider_retries_on_429_and_records_telemetry() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        _ = request
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, json={"error": "rate limit"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"answer": "retried"})}}],
                "usage": {"total_tokens": 42},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = OpenAICompatibleProvider(
        api_key="test-key",
        model_name="nvidia/nemotron-3.5-bolt-e4b",
        base_url="https://integrate.api.nvidia.com/v1",
        max_retries=2,
        client=client,
    )
    res = provider.complete_structured(
        system_prompt="sys",
        user_prompt="usr",
        prompt_version="v1",
        response_model=_DemoSchema,
    )
    assert attempts == 2
    assert res.output.answer == "retried"
    assert res.telemetry.tokens_used == 42

    bad_client = httpx.Client(
        transport=httpx.MockTransport(lambda _req: httpx.Response(500, json={"error": "down"}))
    )
    bad_provider = OpenAICompatibleProvider(
        api_key="test-key",
        model_name="m",
        base_url="https://example.com/v1",
        max_retries=1,
        client=bad_client,
    )
    with pytest.raises(LLMCallError):
        bad_provider.complete_structured(
            system_prompt="sys",
            user_prompt="usr",
            prompt_version="v1",
            response_model=_DemoSchema,
        )


def test_resolve_any_openai_style_api_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    for key in (
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_MODEL",
        "OPENROUTER_API_KEY",
        "GROQ_API_KEY",
        "NVIDIA_NEMOTRON_BOLT_3_5_E4B_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai-key-1234567890")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://custom.llm.local/v1")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o-mini")

    provider = OpenAICompatibleProvider.from_settings(
        settings=RefitSettings(llm_api_key=""),
        env_file=tmp_path / "missing.env",
    )
    assert provider.provider_name == "openai"
    assert provider.base_url == "https://custom.llm.local/v1"
    assert provider.model_name == "gpt-4o-mini"

    def embed_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert "input_type" not in body
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1, 0.2]}]})

    embedder = OpenAICompatibleEmbedder(
        api_key="sk-test-openai-key-1234567890",
        client=httpx.Client(transport=httpx.MockTransport(embed_handler)),
    )
    assert embedder.embed_query("hello") == [0.1, 0.2]

    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(ValueError, match="No LLM API key found"):
        resolve_openai_compatible_config(
            settings=RefitSettings(llm_api_key=""),
            env_file=tmp_path / "missing.env",
        )
