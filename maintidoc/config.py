from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "maintidoc"
    postgres_user: str = "maintidoc"
    postgres_password: str = "maintidoc"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    text_embedding_model: str = "intfloat/multilingual-e5-small"
    clip_model: str = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
    blip_model: str = "Salesforce/blip-image-captioning-base"
    upload_dir: Path = Path("data/uploads")
    processed_dir: Path = Path("data/processed")
    top_k: int = 5

    @property
    def database_url(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def psycopg_url(self) -> str:
        return self.database_url


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    return settings

