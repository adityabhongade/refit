"""Live API tests for NVIDIA NIM / OpenRouter / Groq (only run with pytest -m llm)."""

from pathlib import Path

import pytest
from dotenv import dotenv_values
from pydantic import BaseModel

from refit.llm import OpenAICompatibleProvider
from refit.models import Evidence
from refit.rag import NvidiaNimEmbedder, NvidiaNimReranker

ENV_MY = Path(__file__).resolve().parents[2] / ".env.my"


class _PingOutput(BaseModel):
    ok: bool


def _load_env_my() -> dict[str, str]:
    if not ENV_MY.exists():
        pytest.skip(".env.my not present")
    return {k: v for k, v in dotenv_values(ENV_MY).items() if v is not None}


@pytest.mark.llm
def test_live_nvidia_nim_embed_and_rerank() -> None:
    env = _load_env_my()
    embed_key = env.get("NVIDIA_NEMOTRON_EMBED_3_5_8B_API_KEY", "")
    rerank_key = env.get("NVIDIA_NEMOTRON_RERANK_3_5_8B_API_KEY", "")
    base_url = env.get("NVIDIA_NIM_BASE_URL", "https://integrate.api.nvidia.com/v1")
    if not embed_key or not rerank_key:
        pytest.skip("NVIDIA NIM embed/rerank keys missing in .env.my")

    embedder = NvidiaNimEmbedder(api_key=embed_key, base_url=base_url)
    doc_vecs = embedder.embed_documents(["Use datetime.now(UTC) instead of utcnow."])
    q_vec = embedder.embed_query("replace datetime.utcnow")
    assert len(doc_vecs) == 1
    assert len(doc_vecs[0]) > 0
    assert len(q_vec) == len(doc_vecs[0])

    reranker = NvidiaNimReranker(api_key=rerank_key)
    items = [
        Evidence(
            source="doc", version="3.13", locator="a", text="Cooking pasta recipe.", score=0.5
        ),
        Evidence(
            source="doc",
            version="3.13",
            locator="b",
            text="Use datetime.now(UTC) instead of deprecated datetime.utcnow().",
            score=0.4,
        ),
    ]
    ranked = reranker.rerank("replace datetime.utcnow", items, top_n=2)
    assert len(ranked) == 2
    assert ranked[0].locator == "b"


@pytest.mark.llm
def test_live_llm_structured_completion() -> None:
    env = _load_env_my()
    nim_key = env.get("NVIDIA_NEMOTRON_BOLT_3_5_E4B_API_KEY", "")
    base_url = env.get("NVIDIA_NIM_BASE_URL", "https://integrate.api.nvidia.com/v1")
    if not nim_key:
        pytest.skip("NVIDIA_NEMOTRON_BOLT_3_5_E4B_API_KEY missing in .env.my")

    provider = OpenAICompatibleProvider(
        api_key=nim_key,
        model_name="nvidia/nemotron-3.5-bolt-e4b",
        base_url=base_url,
        provider_name="nvidia_nim",
    )
    res = provider.complete_structured(
        system_prompt="Return JSON with ok=true.",
        user_prompt="Ping",
        prompt_version="live-test",
        response_model=_PingOutput,
    )
    assert res.output.ok is True
    assert res.telemetry.tokens_used > 0
