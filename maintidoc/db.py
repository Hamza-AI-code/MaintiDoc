from contextlib import contextmanager

import psycopg
from pgvector.psycopg import register_vector

from .config import get_settings


@contextmanager
def get_connection():
    settings = get_settings()
    connection = psycopg.connect(settings.psycopg_url)
    register_vector(connection)
    try:
        yield connection
    finally:
        connection.close()


def init_db() -> None:
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS maintidoc_chunks (
                    id BIGSERIAL PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    content_type TEXT NOT NULL,
                    page INTEGER,
                    content TEXT NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                    text_embedding vector(384),
                    image_embedding vector(512),
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS maintidoc_chunks_document_idx "
                "ON maintidoc_chunks(document_id)"
            )
        connection.commit()

