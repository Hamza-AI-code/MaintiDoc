from __future__ import annotations

import json
from typing import Any

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector

from .config import settings

VISUAL_TABLE = "maintidoc_visuals"
DOCUMENT_TABLE = "maintidoc_documents"


def get_connection() -> psycopg.Connection:
    conn = psycopg.connect(settings.database_url)
    register_vector(conn)
    return conn


def ensure_database() -> None:
    """Create the extension and MaintiDoc metadata/visual tables if absent."""
    with psycopg.connect(settings.database_url) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {DOCUMENT_TABLE} (
                document_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                table_name TEXT NOT NULL,
                page_count INTEGER NOT NULL DEFAULT 0,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
            """
        )
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {VISUAL_TABLE} (
                visual_id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                file_path TEXT NOT NULL,
                page_number INTEGER NOT NULL,
                caption TEXT NOT NULL,
                visual_kind TEXT NOT NULL DEFAULT 'page',
                metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                embedding VECTOR(512) NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                UNIQUE(document_id, file_path)
            )
            """
        )
        conn.execute(
            f"CREATE INDEX IF NOT EXISTS idx_{VISUAL_TABLE}_document ON {VISUAL_TABLE}(document_id)"
        )
        conn.commit()


def register_document(
    document_id: str, filename: str, table_name: str, page_count: int
) -> None:
    with get_connection() as conn:
        conn.execute(
            f"""INSERT INTO {DOCUMENT_TABLE}
                (document_id, filename, table_name, page_count)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (document_id) DO UPDATE SET
                    filename = EXCLUDED.filename,
                    table_name = EXCLUDED.table_name,
                    page_count = EXCLUDED.page_count""",
            (document_id, filename, table_name, page_count),
        )
        conn.commit()


def get_document(document_id: str) -> dict[str, Any] | None:
    with get_connection() as conn:
        row = conn.execute(
            f"SELECT document_id, filename, table_name, page_count, created_at FROM {DOCUMENT_TABLE} WHERE document_id=%s",
            (document_id,),
        ).fetchone()
    if not row:
        return None
    return {
        "document_id": row[0],
        "filename": row[1],
        "table_name": row[2],
        "page_count": row[3],
        "created_at": row[4],
    }


def list_documents() -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            f"SELECT document_id, filename, table_name, page_count, created_at FROM {DOCUMENT_TABLE} ORDER BY created_at DESC"
        ).fetchall()
    return [
        {
            "document_id": row[0],
            "filename": row[1],
            "table_name": row[2],
            "page_count": row[3],
            "created_at": row[4],
        }
        for row in rows
    ]


def replace_visual_records(document_id: str, records: list[dict[str, Any]]) -> None:
    """Replace CLIP vectors for one document. Images remain local files."""
    with get_connection() as conn:
        conn.execute(f"DELETE FROM {VISUAL_TABLE} WHERE document_id=%s", (document_id,))
        for item in records:
            conn.execute(
                f"""INSERT INTO {VISUAL_TABLE}
                    (visual_id, document_id, file_path, page_number, caption,
                     visual_kind, metadata, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                    ON CONFLICT (visual_id) DO UPDATE SET
                        caption=EXCLUDED.caption,
                        metadata=EXCLUDED.metadata,
                        embedding=EXCLUDED.embedding""",
                (
                    item["visual_id"],
                    document_id,
                    item["file_path"],
                    int(item["page_number"]),
                    item["caption"],
                    item.get("visual_kind", "page"),
                    json.dumps(item.get("metadata", {}), ensure_ascii=False),
                    Vector(item["embedding"]),
                ),
            )
        conn.commit()


def search_visual_records(
    document_id: str, query_embedding: list[float], limit: int = 5
) -> list[dict[str, Any]]:
    query_vector = Vector(query_embedding)
    with get_connection() as conn:
        rows = conn.execute(
            f"""SELECT visual_id, file_path, page_number, caption, visual_kind,
                       metadata, 1 - (embedding <=> %s) AS similarity
                FROM {VISUAL_TABLE}
                WHERE document_id=%s
                ORDER BY embedding <=> %s
                LIMIT %s""",
            (query_vector, document_id, query_vector, limit),
        ).fetchall()
    return [
        {
            "visual_id": row[0],
            "file_path": row[1],
            "page_number": row[2],
            "caption": row[3],
            "visual_kind": row[4],
            "metadata": row[5] or {},
            "similarity": float(row[6]) if row[6] is not None else 0.0,
        }
        for row in rows
    ]
