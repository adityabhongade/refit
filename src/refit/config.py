"""Application configuration loaded from environment variables and .env."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class RefitSettings(BaseSettings):
    """Central configuration for Refit."""

    model_config = SettingsConfigDict(
        env_prefix="REFIT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: str = "openai_compatible"
    llm_model: str = "nvidia/nemotron-3.5-bolt-e4b"
    llm_api_key: str = ""
    llm_base_url: str = "https://integrate.api.nvidia.com/v1"

    embedding_model: str = "nvidia/nemotron-3.5-embed-8b"
    embedding_base_url: str = "https://integrate.api.nvidia.com/v1"
    embedding_api_key: str = ""

    rerank_model: str = "nvidia/nemotron-3.5-rerank-8b"
    rerank_url: str = (
        "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-8b/reranking"
    )
    rerank_api_key: str = ""

    max_attempts_per_task: int = Field(default=3, ge=1)
    max_tokens_per_run: int = Field(default=200_000, ge=1)
    max_cost_per_run: float = Field(default=5.0, ge=0.0)
    max_wall_clock_seconds: int = Field(default=1800, ge=1)

    state_dir_name: str = ".refit"
    log_level: str = "INFO"

    docker_command: str = "wsl docker"
    sandbox_image: str = "refit-sandbox:py312"
    sandbox_cpus: str = "1.0"
    sandbox_memory: str = "512m"
    sandbox_pids_limit: int = Field(default=64, ge=1)
    sandbox_timeout_seconds: int = Field(default=120, ge=1)


def get_settings() -> RefitSettings:
    """Return a fresh RefitSettings instance."""
    return RefitSettings()
