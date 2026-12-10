from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    database_url: str = os.getenv(
        "DATABASE_URL",
        "postgresql://maintidoc:maintidoc@localhost:5433/maintidoc",
    )
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
    text_embed_model: str = os.getenv(
        "TEXT_EMBED_MODEL",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    )
    text_embed_dim: int = int(os.getenv("TEXT_EMBED_DIM", "384"))
    clip_image_model: str = os.getenv("CLIP_IMAGE_MODEL", "sentence-transformers/clip-ViT-B-32")
    clip_text_model: str = os.getenv(
        "CLIP_TEXT_MODEL", "sentence-transformers/clip-ViT-B-32-multilingual-v1"
    )
    blip_caption_model: str = os.getenv(
        "BLIP_CAPTION_MODEL", "Salesforce/blip-image-captioning-base"
    )
    device: str = os.getenv("DEVICE", "cpu")
    max_images_per_document: int = int(os.getenv("MAX_IMAGES_PER_DOCUMENT", "40"))

    @property
    def db_parts(self) -> dict[str, str | int]:
        parsed = urlparse(self.database_url)
        if parsed.scheme not in {"postgres", "postgresql"}:
            raise ValueError("DATABASE_URL doit commencer par postgresql://")
        database = parsed.path.lstrip("/")
        if not database:
            raise ValueError("Le nom de la base de données manque dans DATABASE_URL")
        return {
            "host": parsed.hostname or "localhost",
            "port": parsed.port or 5432,
            "database": unquote(database),
            "user": unquote(parsed.username or "postgres"),
            "password": unquote(parsed.password or ""),
        }

    @property
    def upload_dir(self) -> Path:
        path = PROJECT_ROOT / "data" / "uploads"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def processed_dir(self) -> Path:
        path = PROJECT_ROOT / "data" / "processed"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def tickets_dir(self) -> Path:
        path = PROJECT_ROOT / "data" / "tickets"
        path.mkdir(parents=True, exist_ok=True)
        return path


settings = Settings()
