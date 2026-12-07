"""Application configuration."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_env: str = "development"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    database_path: str = "data/agrivision.db"
    open_meteo_base_url: str = "https://api.open-meteo.com/v1"
    disease_confidence_threshold: float = 0.70

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
