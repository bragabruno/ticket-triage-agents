"""Settings, read from environment variables."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: Literal["fake", "anthropic"] = "fake"
    llm_model: str = "claude-opus-5-6"
    llm_cache_ttl_seconds: int = 3600
    dedupe_ttl_seconds: int = 600
    max_steps: int = Field(default=12, ge=1, description="Orchestrator turns per ticket.")
    token_budget: int = Field(default=60_000, ge=1, description="Tokens per ticket.")
    confidence_threshold: float = Field(default=0.75, ge=0, le=1)
    database_url: str = "postgresql://triage:triage@localhost:5432/triage"
    redis_url: str = "redis://localhost:6379/0"
    kb_dir: Path = ROOT / "kb"
    data_dir: Path = ROOT / "data"
