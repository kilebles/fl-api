import json
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Logging
    log_level: str = Field(default="SUCCESS", description="Minimum log level (DEBUG, INFO, SUCCESS, WARNING, ERROR, CRITICAL)")
    logs_dir: Path = Field(default=Path("logs"), description="Directory with server log files")
    monitor_url: str | None = Field(default=None, description="flow-stat base URL, e.g. http://192.168.1.100:8080")

    # MCP server & upstream microservice URLs (optional; defaults to public_url when behind Caddy)
    mcp_enabled: bool = Field(default=True, description="Mount the Streamable HTTP MCP endpoint at /api/mcp")
    mcp_gateway_url: str | None = Field(default=None, description="Unified gateway base URL (e.g. Caddy URL) for upstream microservices")
    scenario_api_url: str | None = Field(default=None, description="Direct base URL for fl-scenario (e.g. http://localhost:8020)")
    prompts_api_url: str | None = Field(default=None, description="Direct base URL for fl-prompts (e.g. http://localhost:8040)")
    voice_api_url: str | None = Field(default=None, description="Direct base URL for fl-voice_translator (e.g. http://localhost:8010)")
    footage_api_url: str | None = Field(default=None, description="Direct base URL for fl-footage (e.g. http://localhost:8030)")
    reels_api_url: str | None = Field(default=None, description="Direct base URL for fl-reel (e.g. http://localhost:8050)")
    montage_api_url: str | None = Field(default=None, description="Direct base URL for fl-montage (e.g. http://localhost:8060)")
    limits_api_url: str | None = Field(default=None, description="Direct base URL for fl-limits (e.g. http://localhost:8070)")
    youtube_api_url: str | None = Field(default=None, description="Direct base URL for auto-youtube (e.g. http://localhost:8080)")

    # LOKI Remake API (Modal)
    loki_api_url: str = Field(default="", description="LOKI Remake API base URL (e.g. https://...modal.run)")
    loki_api_token: str = Field(default="", description="LOKI Remake API Bearer token (server-side only)")
    loki_webhook_secret: str = Field(default="", description="LOKI Remake webhook HMAC-SHA256 secret")
    loki_webhook_public_url: str = Field(
        default="",
        description="Explicit public webhook URL; defaults to {frontend_url}/api/webhooks/loki when HTTPS",
    )

    # Antidetect browser backend ("dolphin" or "octo")
    browser_provider: Literal["dolphin", "octo"] = Field(
        default="dolphin",
        description="Browser automation provider: 'dolphin' (Dolphin Anty) or 'octo' (Octo Browser)",
    )
    anty_token: str = Field(default="", description="Dolphin Anty JWT token")
    anty_local_api: str = Field(default="http://localhost:3001", description="Dolphin Anty Local API base URL")
    octo_api_token: str = Field(default="", description="Octo Browser Cloud API token (X-Octo-Api-Token)")
    octo_local_api: str = Field(default="http://localhost:58888", description="Octo Browser Local API base URL")

    # Storage
    accounts_dir: Path = Field(default=Path("accounts"), description="Directory with account_N/ folders")
    accounts_enabled: Annotated[list[str], NoDecode] = Field(
        default=[],
        description='Accounts jobs may use, e.g. "account_1,account_2" or ["account_1","account_2"]; empty = every configured account',
    )
    output_dir: Path = Field(default=Path("output"), description="Root directory for job results")
    download_dir: Path = Field(default=Path("work/_tmp"), description="Scratch directory for downloads before they are renamed into a job folder")
    work_dir: Path = Field(default=Path("work"), description="API jobs: local work folders, removed once results are in the object store")
    database_url: str = Field(default="sqlite+aiosqlite:///data/fl-api.db", description="SQLAlchemy async URL of the job database")

    # Result storage: "local" keeps files in storage_dir and serves them from the API; "s3" uses a bucket
    storage: Literal["local", "s3"] = Field(default="local", description="Where inputs and results are kept")
    storage_dir: Path = Field(default=Path("storage"), description="Local storage folder")
    public_url: str = Field(default="http://127.0.0.1:8000", description="Base URL of this API in links to local files")

    # S3 API (Cloudflare R2 in production, SeaweedFS locally), used with STORAGE=s3
    s3_endpoint_url: str | None = Field(default=None, description="e.g. https://<account>.r2.cloudflarestorage.com or http://localhost:9000")
    s3_region: str = Field(default="auto", description="'auto' for R2")
    s3_bucket: str = Field(default="fl-api", description="Bucket for inputs and results")
    s3_access_key: str = Field(default="", description="S3 access key id")
    s3_secret_key: str = Field(default="", description="S3 secret access key")
    s3_url_ttl: int = Field(default=3600, description="Lifetime of presigned download links, seconds")

    # LLM (prompt generation)
    google_api_key: str = Field(default="", description="Gemini API key")
    openai_api_key: str = Field(default="", description="OpenAI API key (gpt-* models)")
    prompt_template_model: str = Field(default="gemini-2.5-flash", description="Model that extracts templates from briefs")
    prompt_parallel_runs: int = Field(default=2, description="Prompt generation runs at once")
    infographics_model: str = Field(default="gemini-2.5-flash", description="Gemini model of the infographics pipeline")
    infographics_llm: str = Field(default="cli", description="Card pipeline models: cli — agy by subscription only; api — the paid Gemini API (on purpose only)")
    infographics_cli_model: str = Field(default="gemini-4-neon-low", description="agy model of the card pipeline")
    agy_path: str = Field(default="", description="Antigravity CLI (agy) binary; empty — PATH and the usual places")
    renderer_dir: Path = Field(default=Path("renderer"), description="Remotion project that renders infographic cards")
    render_concurrency: int | None = Field(default=None, description="Chrome tabs per render (None = Remotion default; 1 on a small server)")
    infographics_parallel_runs: int = Field(default=2, description="Infographic runs at once (search one at a time, renders share the tabs)")
    gpu_cards: bool = Field(default=True, description="Card renders go to the GPU worker (render-pc) when one with `cards` is online")
    gpu_cards_claim_wait: float = Field(default=1800, description="Seconds a card job may wait for the GPU worker before the server renders it")

    # Web API & Auth
    api_token: str = Field(default="", description="Bearer token for internal/service API access; empty disables token auth")
    auth_required: bool = Field(default=True, description="Require user session cookie (or API_TOKEN) on /api/*")
    auth_secret: str = Field(default="", description="HMAC secret for OAuth state cookies; generated per-process if empty")
    auth_cookie_name: str = Field(default="fl_session", description="Name of the HttpOnly session cookie")
    auth_session_days: int = Field(default=30, description="Sliding session lifetime in days")
    frontend_url: str = Field(default="http://localhost:3000", description="Frontend base URL for OAuth redirects and Origin checks")
    google_client_id: str = Field(default="", description="Google OAuth 2.0 Client ID")
    google_client_secret: str = Field(default="", description="Google OAuth 2.0 Client Secret")
    resend_api_key: str = Field(default="", description="Resend API key (re_...) for auth emails")
    resend_from: str = Field(default="Motion Pr <noreply@updates.tunnlx.com>", description="Verified sender address for Resend emails")
    admin_emails: Annotated[list[str], NoDecode] = Field(default=[], description="Emails that are automatically granted the admin role")
    first_user_admin: bool = Field(default=True, description="Grant admin role to the first registered user and claim legacy unowned rows")
    default_user_tabs: Annotated[list[str], NoDecode] = Field(
        default=[], description="Tabs a newly registered non-admin user gets (e.g. videos,edit for clients); empty — all tabs")
    default_user_tab_limits: Annotated[dict[str, int], NoDecode] = Field(
        default={}, description="Daily launch limits a newly registered non-admin user gets (e.g. videos=5); empty — none")
    cors_origins: Annotated[list[str], NoDecode] = Field(default=["http://localhost:3000", "http://127.0.0.1:3000"], description="Origins of the web frontend")

    @field_validator("default_user_tab_limits", mode="before")
    @classmethod
    def _parse_tab_limits(cls, value: Any) -> dict[str, int]:
        """`videos=5,edit=10` or JSON `{"videos": 5}` → `{tab: limit}`."""
        if not value:
            return {}
        if isinstance(value, str):
            raw = value.strip()
            if raw.startswith("{"):
                value = json.loads(raw)
            else:
                value = dict(part.split("=", 1) for part in raw.split(",") if "=" in part)
        return {str(k).strip(): int(str(v).strip()) for k, v in dict(value).items() if str(k).strip() and int(str(v).strip()) > 0}

    @field_validator("accounts_enabled", "video_first_accounts", "admin_emails", "cors_origins", "image_model_names", "default_user_tabs", mode="before")
    @classmethod
    def _parse_str_list(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                return []
            if raw.startswith("["):
                parsed = json.loads(raw)
                return [str(item).strip() for item in parsed if str(item).strip()]
            return [part.strip() for part in raw.split(",") if part.strip()]
        return [str(item).strip() for item in value if str(item).strip()]

    # Flow API
    api_url: str = Field(
        default="https://aisandbox-pa.clients6.google.com/v1/video:batchAsyncGenerateVideoText",
        description="Veo text-to-video endpoint URL",
    )
    polling_url: str = Field(
        default="https://aisandbox-pa.clients6.google.com/v1/video:batchCheckAsyncVideoGenerationStatus",
        description="Video status polling endpoint URL",
    )
    api_timeout: float = Field(default=30.0, description="API request timeout in seconds")
    image_api_timeout: float = Field(default=120.0, description="Timeout for image generation API requests (blocking call)")
    polling_timeout: float = Field(default=600.0, description="Polling timeout in seconds")

    # Flow frontend / labs.google session
    labs_url: str = Field(
        default="https://flow.google.com/",
        description="Flow home URL opened in the browser profile (reCAPTCHA + project discovery)",
    )
    flow_base_url: str = Field(
        default="https://flow.google.com",
        description="Flow frontend origin used for Origin/Referer headers and project pages",
    )
    labs_base_url: str = Field(
        default="https://labs.google",
        description="Legacy Google Labs base URL (next-auth session that issues the API access token, tRPC project/media endpoints)",
    )
    labs_session_refresh_interval: float = Field(
        default=1200.0,
        description="Seconds between labs.google session refreshes (access tokens live ~1h)",
    )

    # reCAPTCHA
    recaptcha_site_key: str = Field(default="6LdsFiUsAAAAAIjVDZcuLhaHiDn5nnHVXVRQGeMV", description="reCAPTCHA site key")
    recaptcha_action: str = Field(default="VIDEO_GENERATION", description="Default reCAPTCHA action name")
    reload_every_min: int = Field(default=8, description="Minimum tokens before page reload")
    reload_every_max: int = Field(default=25, description="Maximum tokens before page reload")
    reload_timeout: float = Field(default=15.0, description="Timeout in seconds for page reload")

    # Generation defaults
    video_aspect_ratio: str = Field(default="VIDEO_ASPECT_RATIO_LANDSCAPE", description="Video aspect ratio")
    video_model_key: str = Field(default="veo_3_1_t2v_lite_low_priority", description="Text-to-video model key")
    i2v_model_key: str = Field(default="veo_3_1_r2v_lite_low_priority", description="Image-to-video model key")
    flash_t2v_model_key: str = Field(default="macaron_cookie_t2v_10s", description="Text-to-video model of the flash_t2v and f2v modes (Omni 1.2 Flash)")
    flash_i2v_model_key: str = Field(default="macaron_cookie_r2v_10s", description="Image-to-video model of the flash_i2v mode (Omni 1.2 Flash)")
    f2v_model_key: str = Field(default="macaron_cookie_t2v_10s", description="Frame-to-video model for f2v clips after the first one")
    interpolation_model_key: str = Field(
        default="veo_3_1_interpolation_lite_low_priority",
        description="Start+end frame interpolation model key",
    )
    image_model_name: str = Field(
        default="BELUGA",
        description="Primary image model for flowMedia:batchGenerateImages; BELUGA = Nano Banana 2.1, BELUGA_THINKING_MED = Nano Banana 3",
    )
    image_model_names: Annotated[list[str], NoDecode] = Field(
        default=["BELUGA", "BELUGA_THINKING_MED"],
        description="Ordered image models tried per account (BELUGA = Nano Banana 2.1, BELUGA_THINKING_MED = Nano Banana 3); switches on per-model quota/404",
    )

    @property
    def image_models(self) -> list[str]:
        """Ordered deduplicated list of image models to use."""
        raw = list(self.image_model_names)
        if "image_model_name" in self.model_fields_set and "image_model_names" not in self.model_fields_set:
            raw = [self.image_model_name, *raw]
        seen: list[str] = []
        for model in raw:
            if model and model not in seen:
                seen.append(model)
        return seen or [self.image_model_name]

    # Rotation & Concurrency
    rotate_every_generations: int = Field(default=300, description="Rotate account after this many successful generations")
    max_active_browsers: int = Field(
        default=4,
        ge=0,
        description="Max browser profiles open simultaneously in parallel mode (0 = unlimited)",
    )
    video_first_accounts: Annotated[list[str], NoDecode] = Field(
        default=[],
        description='Accounts that leave images to the others (Ultra), e.g. "account_1,account_2": an image only when no other account can make one or the image accounts fall behind',
    )
    image_help_wait: float = Field(default=60.0, ge=0, description="Seconds a video-first account waits for a ready image before it helps with images")


@lru_cache
def get_settings() -> Settings:
    return Settings()
