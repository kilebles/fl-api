"""Model settings of the infographics pipeline, taken from fl-api's Settings (.env)."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from src.core.settings import get_settings as get_app_settings
from src.infographics.services.llm import AgyAsker, ChainAsker, GeminiApiAsker, JsonAsker


class GoogleAISettings(BaseModel):
    api_key: str = ""
    model: str = "gemini-2.5-flash"


class CliSettings(BaseModel):
    mode: str = "cli"  # cli — agy by subscription, the API as a fallback; api — the API only
    model: str = "gemini-4-neon-low"
    agy_path: str = ""
    work_dir: Path | None = None


class Settings(BaseModel):
    google: GoogleAISettings
    cli: CliSettings = CliSettings()


def get_settings() -> Settings:
    app = get_app_settings()
    return Settings(
        google=GoogleAISettings(api_key=app.google_api_key, model=app.infographics_model),
        cli=CliSettings(mode=app.infographics_llm, model=app.infographics_cli_model, agy_path=app.agy_path,
                        work_dir=app.work_dir / "infographics" / "_agy"),
    )


def build_asker(settings: Settings) -> JsonAsker:
    """agy first (subscription), the paid API after it — or the API only with `INFOGRAPHICS_LLM=api`."""
    api = GeminiApiAsker(settings.google.api_key, settings.google.model)
    if settings.cli.mode == "api":
        return api
    agy = AgyAsker(settings.cli.model, settings.cli.agy_path, work_root=settings.cli.work_dir)
    return ChainAsker([agy, api] if settings.google.api_key else [agy])
