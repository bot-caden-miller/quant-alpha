"""Application settings loaded from environment / .env file."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application-wide configuration.

    All fields can be overridden via environment variables or a .env file.
    """

    # Alpaca API
    alpaca_api_key: str = "dummy_key"
    alpaca_secret_key: str = "dummy_secret"
    alpaca_base_url: str = "https://paper-api.alpaca.markets"

    # Database
    database_url: str = "sqlite:///./quant_alpha.db"

    # App
    log_level: str = "INFO"
    app_env: str = "development"

    # Scheduler
    enable_scheduler: bool = False
    market_data_refresh_minutes: int = 5

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
