"""Single LLM provider interface returning validated structured output."""

import json
import os
import time
from pathlib import Path
from typing import Any, Protocol, TypeVar

import httpx
from dotenv import dotenv_values
from pydantic import BaseModel, Field, ValidationError

from refit.config import RefitSettings, get_settings
from refit.llm.cache import LLMCache, make_cache_key
from refit.llm.secrets import assert_no_secrets

TModel = TypeVar("TModel", bound=BaseModel)


class BudgetExceededError(RuntimeError):
    """Raised when token, cost, or wall-clock budget is exceeded."""


class LLMCallError(RuntimeError):
    """Raised when an LLM call fails after bounded retries."""


class LLMTelemetry(BaseModel):
    """Telemetry recorded for every LLM call."""

    provider: str
    model: str
    prompt_version: str
    tokens_used: int = Field(ge=0)
    latency_ms: float = Field(ge=0.0)
    cost: float = Field(ge=0.0)
    cached: bool = False


class LLMResult[T: BaseModel](BaseModel):
    """Structured LLM output paired with call telemetry."""

    output: T
    telemetry: LLMTelemetry


class LLMProvider(Protocol):
    """Protocol for all LLM calls in Refit."""

    provider_name: str
    model_name: str

    def complete_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        prompt_version: str,
        response_model: type[TModel],
        temperature: float = 0.0,
    ) -> LLMResult[TModel]:
        """Execute a structured-output call and return a validated Pydantic model."""
        ...


class FakeLLMProvider:
    """Deterministic offline LLM provider for unit tests."""

    def __init__(
        self,
        responses: list[BaseModel | str],
        *,
        model_name: str = "fake-model",
        tokens_per_call: int = 100,
        cost_per_call: float = 0.001,
        cache: LLMCache | None = None,
    ) -> None:
        self.provider_name = "fake"
        self.model_name = model_name
        self._responses = list(responses)
        self.tokens_per_call = tokens_per_call
        self.cost_per_call = cost_per_call
        self.cache = cache or LLMCache()
        self.calls: list[dict[str, str]] = []

    def complete_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        prompt_version: str,
        response_model: type[TModel],
        temperature: float = 0.0,
    ) -> LLMResult[TModel]:
        """Return the next queued fake response, enforcing secret scan & cache."""
        combined = f"{system_prompt}\n{user_prompt}"
        assert_no_secrets(combined)

        key = make_cache_key(
            provider=self.provider_name,
            model=self.model_name,
            params={"temperature": temperature, "prompt_version": prompt_version},
            prompt_text=combined,
            schema_name=response_model.__name__,
        )
        cached_raw = self.cache.get(key)
        if cached_raw is not None:
            parsed = response_model.model_validate_json(cached_raw)
            return LLMResult(
                output=parsed,
                telemetry=LLMTelemetry(
                    provider=self.provider_name,
                    model=self.model_name,
                    prompt_version=prompt_version,
                    tokens_used=0,
                    latency_ms=0.0,
                    cost=0.0,
                    cached=True,
                ),
            )

        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "prompt_version": prompt_version,
            }
        )
        if not self._responses:
            raise LLMCallError("FakeLLMProvider has no more queued responses.")

        item = self._responses.pop(0)
        if isinstance(item, str):
            parsed = response_model.model_validate_json(item)
        else:
            parsed = response_model.model_validate(item.model_dump())

        self.cache.set(key, parsed.model_dump_json())
        return LLMResult(
            output=parsed,
            telemetry=LLMTelemetry(
                provider=self.provider_name,
                model=self.model_name,
                prompt_version=prompt_version,
                tokens_used=self.tokens_per_call,
                latency_ms=1.0,
                cost=self.cost_per_call,
                cached=False,
            ),
        )


class OpenAICompatibleProvider:
    """HTTP client for OpenAI-compatible chat completions (NVIDIA NIM, OpenRouter, Groq)."""

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str,
        base_url: str,
        provider_name: str = "openai_compatible",
        max_retries: int = 2,
        timeout_seconds: float = 30.0,
        cost_per_1k_tokens: float = 0.0,
        cache: LLMCache | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("LLM API key must not be empty.")
        self.api_key = api_key
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.provider_name = provider_name
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds
        self.cost_per_1k_tokens = cost_per_1k_tokens
        self.cache = cache or LLMCache()
        self._client = client

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        url = f"{self.base_url}/chat/completions"
        if self._client is not None:
            resp = self._client.post(url, json=payload, headers=headers)
        else:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(url, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            raise LLMCallError("Expected JSON object from chat completions endpoint.")
        return data

    def complete_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        prompt_version: str,
        response_model: type[TModel],
        temperature: float = 0.0,
    ) -> LLMResult[TModel]:
        """Call chat completions with bounded retries, secret scan, cache, and validation."""
        combined = f"{system_prompt}\n{user_prompt}"
        assert_no_secrets(combined)

        key = make_cache_key(
            provider=self.provider_name,
            model=self.model_name,
            params={"temperature": temperature, "prompt_version": prompt_version},
            prompt_text=combined,
            schema_name=response_model.__name__,
        )
        cached_raw = self.cache.get(key)
        if cached_raw is not None:
            parsed = response_model.model_validate_json(cached_raw)
            return LLMResult(
                output=parsed,
                telemetry=LLMTelemetry(
                    provider=self.provider_name,
                    model=self.model_name,
                    prompt_version=prompt_version,
                    tokens_used=0,
                    latency_ms=0.0,
                    cost=0.0,
                    cached=True,
                ),
            )

        schema_hint = json.dumps(response_model.model_json_schema())
        payload: dict[str, Any] = {
            "model": self.model_name,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": f"{system_prompt}\n\nRespond ONLY with JSON matching: {schema_hint}",
                },
                {"role": "user", "content": user_prompt},
            ],
        }

        last_err: Exception | None = None
        start = time.monotonic()
        for attempt in range(self.max_retries + 1):
            try:
                body = self._post(payload)
                choices = body.get("choices") or []
                content = str(choices[0]["message"]["content"])
                parsed = response_model.model_validate_json(content)
                usage = body.get("usage") or {}
                tokens = int(usage.get("total_tokens", 0))
                latency_ms = (time.monotonic() - start) * 1000.0
                cost = (tokens / 1000.0) * self.cost_per_1k_tokens
                self.cache.set(key, parsed.model_dump_json())
                return LLMResult(
                    output=parsed,
                    telemetry=LLMTelemetry(
                        provider=self.provider_name,
                        model=self.model_name,
                        prompt_version=prompt_version,
                        tokens_used=tokens,
                        latency_ms=latency_ms,
                        cost=cost,
                        cached=False,
                    ),
                )
            except (
                httpx.TimeoutException,
                httpx.HTTPStatusError,
                KeyError,
                IndexError,
                ValidationError,
                json.JSONDecodeError,
            ) as exc:
                last_err = exc
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code not in (
                    429,
                    500,
                    502,
                    503,
                    504,
                ):
                    break
                if attempt < self.max_retries:
                    continue

        raise LLMCallError(f"LLM call failed after {self.max_retries + 1} attempts: {last_err}")

    @classmethod
    def from_settings(
        cls,
        settings: RefitSettings | None = None,
        *,
        env_file: Path | None = None,
        client: httpx.Client | None = None,
    ) -> "OpenAICompatibleProvider":
        """Build an OpenAICompatibleProvider from RefitSettings or OpenAI-style env vars."""
        provider_name, base_url, api_key, model_name = resolve_openai_compatible_config(
            settings=settings,
            env_file=env_file,
        )
        return cls(
            api_key=api_key,
            model_name=model_name,
            base_url=base_url,
            provider_name=provider_name,
            client=client,
        )


def resolve_openai_compatible_config(
    *,
    settings: RefitSettings | None = None,
    env_file: Path | None = None,
) -> tuple[str, str, str, str]:
    """Resolve (provider_name, base_url, api_key, model_name) from settings or env.

    Supports REFIT_LLM_*, standard OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL,
    and OpenRouter / Groq / NVIDIA NIM keys in environment or .env.my.
    """
    cfg = settings or get_settings()
    file_env: dict[str, str] = {}
    candidate_file = env_file or Path(".env.my")
    if candidate_file.exists():
        file_env = {k: v for k, v in dotenv_values(candidate_file).items() if v}

    def _get(key: str) -> str:
        return os.environ.get(key) or file_env.get(key) or ""

    if cfg.llm_api_key:
        base = cfg.llm_base_url or "https://api.openai.com/v1"
        return cfg.llm_provider, base, cfg.llm_api_key, cfg.llm_model

    openai_key = _get("OPENAI_API_KEY")
    if openai_key:
        base = _get("OPENAI_BASE_URL") or cfg.llm_base_url or "https://api.openai.com/v1"
        model = _get("OPENAI_MODEL") or cfg.llm_model
        return "openai", base, openai_key, model

    nim_key = _get("NVIDIA_NEMOTRON_BOLT_3_5_E4B_API_KEY")
    if nim_key:
        base = _get("NVIDIA_NIM_BASE_URL") or "https://integrate.api.nvidia.com/v1"
        return "nvidia_nim", base, nim_key, cfg.llm_model

    openrouter_key = _get("OPENROUTER_API_KEY")
    if openrouter_key:
        model = _get("OPENROUTER_MODEL") or cfg.llm_model
        return "openrouter", "https://openrouter.ai/api/v1", openrouter_key, model

    groq_key = _get("GROQ_API_KEY")
    if groq_key:
        model = _get("GROQ_MODEL") or cfg.llm_model
        return "groq", "https://api.groq.com/openai/v1", groq_key, model

    raise ValueError(
        "No LLM API key found. Set REFIT_LLM_API_KEY or OPENAI_API_KEY (or provider key in .env)."
    )
