from __future__ import annotations

from dataclasses import dataclass

from .db import get_connection
from .embeddings import encode_clip_query, encode_query


@dataclass
class RetrievedChunk:
    document: str
    page: int | None
    content_type: str
    content: str
    metadata: dict
    score: float


def search_text(query: str, top_k: int = 5, document_id: str | None = None) -> list[RetrievedChunk]:
    embedding = encode_query(query)
    sql = [
        """
        SELECT filename, page, content_type, content, metadata,
               1 - (text_embedding <=> %s::vector) AS score
        FROM maintidoc_chunks
        WHERE text_embedding IS NOT NULL
        """
    ]
    params: list = [embedding]
    if document_id:
        sql.append("AND document_id = %s")
        params.append(document_id)
    sql.append("ORDER BY text_embedding <=> %s::vector LIMIT %s")
    params.extend([embedding, top_k])

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("\n".join(sql), params)
            rows = cursor.fetchall()
    return [
        RetrievedChunk(row[0], row[1], row[2], row[3], row[4] or {}, float(row[5]))
        for row in rows
    ]


def search_images(query: str, top_k: int = 5, document_id: str | None = None) -> list[RetrievedChunk]:
    embedding = encode_clip_query(query)
    sql = [
        """
        SELECT filename, page, content_type, content, metadata,
               1 - (image_embedding <=> %s::vector) AS score
        FROM maintidoc_chunks
        WHERE content_type = 'image' AND image_embedding IS NOT NULL
        """
    ]
    params: list = [embedding]
    if document_id:
        sql.append("AND document_id = %s")
        params.append(document_id)
    sql.append("ORDER BY image_embedding <=> %s::vector LIMIT %s")
    params.extend([embedding, top_k])

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("\n".join(sql), params)
            rows = cursor.fetchall()
    return [
        RetrievedChunk(row[0], row[1], row[2], row[3], row[4] or {}, float(row[5]))
        for row in rows
    ]


def list_documents() -> list[dict]:
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT document_id, filename,
                       COUNT(*) FILTER (WHERE content_type='text') AS text_count,
                       COUNT(*) FILTER (WHERE content_type='table') AS table_count,
                       COUNT(*) FILTER (WHERE content_type='image') AS image_count,
                       MAX(created_at) AS created_at
                FROM maintidoc_chunks
                GROUP BY document_id, filename
                ORDER BY created_at DESC
                """
            )
            rows = cursor.fetchall()
    return [
        {
            "document_id": row[0],
            "filename": row[1],
            "text_count": row[2],
            "table_count": row[3],
            "image_count": row[4],
            "created_at": row[5].isoformat(),
        }
        for row in rows
    ]

