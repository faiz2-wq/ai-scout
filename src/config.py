"""Application configuration loaded securely from environment variables and .env."""

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed application settings."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Google Gemini API
    gemini_api_key: Optional[str] = Field(default=None, alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_MODEL")

    # Database (PostgreSQL primary, optional SQLite offline dev fallback)
    database_url: str = Field(
        default="postgresql+psycopg://postgres:postgres@localhost:5432/job_agent",
        alias="DATABASE_URL",
    )
    allow_sqlite_fallback: bool = Field(default=True, alias="ALLOW_SQLITE_FALLBACK")
    sqlite_fallback_path: str = Field(
        default="data/jobs_dev.db", alias="SQLITE_FALLBACK_PATH"
    )

    # Optional external search APIs
    google_api_key: Optional[str] = Field(default=None, alias="GOOGLE_API_KEY")
    google_cse_id: Optional[str] = Field(default=None, alias="GOOGLE_CSE_ID")
    serpapi_api_key: Optional[str] = Field(default=None, alias="SERPAPI_API_KEY")
    tavily_api_key: Optional[str] = Field(default=None, alias="TAVILY_API_KEY")

    # Source toggles
    enable_free_search: bool = Field(default=True, alias="ENABLE_FREE_SEARCH")
    enable_public_feeds: bool = Field(default=True, alias="ENABLE_PUBLIC_FEEDS")
    enable_gemini_grounding: bool = Field(
        default=False, alias="ENABLE_GEMINI_GROUNDING"
    )

    # Network & rate-limit settings
    request_timeout_seconds: int = Field(default=6, alias="REQUEST_TIMEOUT_SECONDS")
    max_results_per_keyword: int = Field(default=6, alias="MAX_RESULTS_PER_KEYWORD")
    max_pages_to_fetch: int = Field(default=10, alias="MAX_PAGES_TO_FETCH")
    search_rate_limit_seconds: float = Field(
        default=0.35, alias="SEARCH_RATE_LIMIT_SECONDS"
    )
    fetch_rate_limit_seconds: float = Field(
        default=0.2, alias="FETCH_RATE_LIMIT_SECONDS"
    )
    user_agent: str = Field(
        default="DelhiNCRAIJobAgent/1.0 (+public-job-research)",
        alias="USER_AGENT",
    )

    # Daily automated search scheduler
    auto_search_enabled: bool = Field(default=False, alias="AUTO_SEARCH_ENABLED")
    daily_search_hour: int = Field(default=9, ge=0, le=23, alias="DAILY_SEARCH_HOUR")
    daily_search_minute: int = Field(
        default=0, ge=0, le=59, alias="DAILY_SEARCH_MINUTE"
    )
    scheduler_timezone: str = Field(default="Asia/Kolkata", alias="SCHEDULER_TIMEZONE")

    # Service endpoints
    api_host: str = Field(default="127.0.0.1", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    api_base_url: str = Field(default="http://127.0.0.1:8000", alias="API_BASE_URL")

    # Logging
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    @property
    def has_gemini(self) -> bool:
        return bool(self.gemini_api_key and self.gemini_api_key.strip())

    @property
    def has_google_cse(self) -> bool:
        return bool(
            self.google_api_key
            and self.google_api_key.strip()
            and self.google_cse_id
            and self.google_cse_id.strip()
        )

    @property
    def has_serpapi(self) -> bool:
        return bool(self.serpapi_api_key and self.serpapi_api_key.strip())

    @property
    def has_tavily(self) -> bool:
        return bool(self.tavily_api_key and self.tavily_api_key.strip())

    @property
    def resolved_sqlite_path(self) -> Path:
        path = Path(self.sqlite_fallback_path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path

    def configured_providers(self) -> list[str]:
        providers: list[str] = []
        if self.has_serpapi:
            providers.append("serpapi")
        if self.has_google_cse:
            providers.append("google_cse")
        if self.has_tavily:
            providers.append("tavily")
        if self.enable_free_search:
            providers.append("duckduckgo")
        if self.enable_public_feeds:
            providers.append("public_feeds")
        return providers


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
