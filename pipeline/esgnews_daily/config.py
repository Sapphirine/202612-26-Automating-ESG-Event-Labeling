"""Settings of the pipeline, from environment variables or the .env file in the root of the repository."""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = ROOT / "db" / "schema.sql"
PROMPT = Path(__file__).with_name("prompt.toml")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    apca_api_key_id: str = ""
    apca_api_secret_key: str = ""
    min_body_chars: int = 100  # a shorter text is not an article

    airflow_home: Path = ROOT / "data" / "airflow"  # AIRFLOW_HOME of `esgnews-daily airflow`: its database, logs and settings
    airflow_user: str = "admin"  # the login of the Airflow web page; for local use
    airflow_password: str = "admin"
    dags_folder: Path = ROOT / "pipeline" / "dags"  # where Airflow looks for the DAG
    daily_db: Path = ROOT / "data" / "daily.db"  # the database the API reads
    daily_work: Path = ROOT / "data" / "work"  # files between the steps of a day, one folder per report date

    student_dir: Path = ROOT / "models" / "student"  # the student, a folder saved with save_pretrained (weights, config, tokenizer)
    threshold: float = 0.7025  # an article with a higher score goes to the LLM; set on the validation split of the student's training
    max_length: int = 2048  # tokens of an article the student reads

    gemini_project: str = ""  # Google Cloud project billed for the calls; sign in once with: gcloud auth application-default login
    gemini_location: str = "global"
    gemini_model: str = "gemini-3.8-flash"
    gemini_thinking: str = "medium"
    gemini_max_tokens: int = 2048  # for Gemini the thinking tokens count against it
    llm_threads: int = 8
    max_failed: float = 0.1  # the step fails when more than this share of the LLM answers stays invalid

    @property
    def model_version(self) -> str:
        return f"{self.student_dir.name} + {self.gemini_model}"


settings = Settings()
