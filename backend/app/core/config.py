"""Application settings loaded from environment variables."""

from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized configuration for the FastAPI backend."""

    app_name: str = Field(default="MXcomp Conversational Search API")
    app_version: str = Field(default="0.2.0")
    environment: str = Field(default="development")
    host: str = Field(default="127.0.0.1")
    port: int = Field(default=8000)
    cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173",
        description="Comma-separated list of allowed CORS origins.",
    )
    gemini_api_key: str = Field(
        default="",
        description="Google Gemini API key kept strictly on the backend.",
    )
    gemini_model: str = Field(
        default="gemini-2.5-flash",
        description="Default Gemini model identifier.",
    )
    gemini_timeout_seconds: int = Field(
        default=25,
        ge=5,
        le=120,
        description="Timeout in seconds for Gemini API calls.",
    )
    serpapi_api_key: str = Field(
        default="",
        description="SerpAPI key kept strictly on the backend.",
    )
    serpapi_timeout_seconds: int = Field(
        default=20,
        ge=5,
        le=60,
        description="Timeout in seconds for SerpAPI HTTP calls.",
    )
    serpapi_default_location: str = Field(
        default="Mexico",
        description="Default geographic location for Google Shopping queries.",
    )
    serpapi_default_gl: str = Field(default="mx")
    serpapi_default_hl: str = Field(default="es")
    serpapi_cache_ttl_seconds: int = Field(
        default=600,
        ge=0,
        le=86400,
        description="TTL in seconds for SerpAPI response cache (0 disables cache).",
    )
    serpapi_cache_max_entries: int = Field(
        default=128,
        ge=1,
        le=2048,
        description="Maximum cached SerpAPI search/detail responses.",
    )
    serpapi_max_retries: int = Field(
        default=1,
        ge=0,
        le=2,
        description="Maximum retries for strictly transient SerpAPI network/5xx errors.",
    )
    log_level: str = Field(
        default="INFO",
        description="Python logging level for diagnostic terminal output.",
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origin_list(self) -> list[str]:
        """Return parsed list of CORS origins."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()

