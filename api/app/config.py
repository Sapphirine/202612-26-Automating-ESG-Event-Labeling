"""Settings of the API, from environment variables or the .env file in the root of the repository."""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    daily_db: Path = ROOT / "data" / "daily.db"  # the database the pipeline writes; opened read-only
    frontend_dir: Path = ROOT / "frontend"  # the static web app, served at / when the folder exists
    cors_origins: list[str] = ["*"]  # origins of the frontend; the API has no authentication and is for local use


settings = Settings()
