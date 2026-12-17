from __future__ import annotations

import hashlib
import json
import re
import shutil
import uuid
from pathlib import Path
from functools import lru_cache

import pymupdf
import pdfplumber
from llama_index.core import Document
from PIL import Image

from .config import get_settings
from .db import get_connection
from .embeddings import encode_image, encode_text


def _clean_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    text = _clean_text(text)
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        if end < len(text):
            boundary = text.rfind("\n", start, end)
            if boundary <= start:
                boundary = text.rfind(". ", start, end)
            if boundary > start:
                end = boundary + 1
        chunk = _clean_text(text[start:end])
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


@lru_cache
def _get_blip_models():
    from transformers import BlipForConditionalGeneration, BlipProcessor

    settings = get_settings()
    processor = BlipProcessor.from_pretrained(settings.blip_model)
    model = BlipForConditionalGeneration.from_pretrained(settings.blip_model)
    return processor, model


def _caption_image(image_path: Path) -> str:
    """Generate a BLIP caption lazily, falling back when optional image assets are unavailable."""
    try:
        processor, model = _get_blip_models()
        image = Image.open(image_path).convert("RGB")
        inputs = processor(image, return_tensors="pt")
        output = model.generate(**inputs, max_new_tokens=40)
        caption = processor.decode(output[0], skip_special_tokens=True)
        return caption.strip()
    except Exception as exc:
        return f"Image extraite du PDF (description automatique indisponible: {type(exc).__name__})"


def _insert_chunk(
    *,
    document_id: str,
    filename: str,
    content_type: str,
    page: int | None,
    content: str,
    metadata: dict,
    text_embedding: list[float] | None = None,
    image_embedding: list[float] | None = None,
) -> None:
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO maintidoc_chunks
                    (document_id, filename, content_type, page, content, metadata,
                     text_embedding, image_embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    document_id,
                    filename,
                    content_type,
                    page,
                    content,
                    json.dumps(metadata, ensure_ascii=False),
                    text_embedding,
                    image_embedding,
                ),
            )
        connection.commit()


def ingest_pdf(pdf_path: str | Path) -> dict:
    source = Path(pdf_path)
    if not source.exists():
        raise FileNotFoundError(source)

    settings = get_settings()
    document_id = hashlib.sha256(
        source.read_bytes()
    ).hexdigest()[:16]
    upload_dir = settings.upload_dir
    processed_dir = settings.processed_dir / document_id
    image_dir = processed_dir / "images"
    upload_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    stored_pdf = upload_dir / source.name
    if source.resolve() != stored_pdf.resolve():
        shutil.copy2(source, stored_pdf)

    counts = {"text_chunks": 0, "table_chunks": 0, "image_chunks": 0}

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "DELETE FROM maintidoc_chunks WHERE document_id = %s",
                (document_id,),
            )
        connection.commit()

    # LlamaIndex representation: use Document objects for the extracted text.
    llama_documents: list[Document] = []
    with pymupdf.open(source) as pdf:
        for page_number in range(len(pdf)):
            page = pdf.load_page(page_number)
            text = _clean_text(page.get_text("text"))
            if text:
                llama_documents.append(
                    Document(
                        text=text,
                        metadata={
                            "document_id": document_id,
                            "filename": source.name,
                            "page": page_number + 1,
                            "content_type": "text",
                        },
                    )
                )
            for chunk_index, chunk in enumerate(chunk_text(text)):
                _insert_chunk(
                    document_id=document_id,
                    filename=source.name,
                    content_type="text",
                    page=page_number + 1,
                    content=chunk,
                    metadata={
                        "document_id": document_id,
                        "chunk_index": chunk_index,
                        "llamaindex": True,
                    },
                    text_embedding=encode_text(chunk),
                )
                counts["text_chunks"] += 1

            for image_index, image_info in enumerate(page.get_images(full=True)):
                xref = image_info[0]
                try:
                    pixmap = pymupdf.Pixmap(pdf, xref)
                    if pixmap.n > 4:
                        pixmap = pymupdf.Pixmap(pymupdf.csRGB, pixmap)
                    image_path = image_dir / f"page-{page_number + 1}-image-{image_index + 1}.png"
                    pixmap.save(image_path)
                    if pixmap.width < 32 or pixmap.height < 32:
                        continue
                    caption = _caption_image(image_path)
                    description = (
                        f"{caption}. Image extraite de {source.name}, "
                        f"page {page_number + 1}."
                    )
                    _insert_chunk(
                        document_id=document_id,
                        filename=source.name,
                        content_type="image",
                        page=page_number + 1,
                        content=description,
                        metadata={
                            "document_id": document_id,
                            "image_path": str(image_path.resolve()),
                            "caption": caption,
                            "xref": xref,
                        },
                        text_embedding=encode_text(description),
                        image_embedding=encode_image(str(image_path)),
                    )
                    counts["image_chunks"] += 1
                except Exception:
                    continue

    with pdfplumber.open(source) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            for table_index, table in enumerate(page.extract_tables() or []):
                rows = [
                    " | ".join("" if cell is None else str(cell).strip() for cell in row)
                    for row in table
                    if any(cell is not None and str(cell).strip() for cell in row)
                ]
                table_text = "\n".join(rows)
                if not table_text.strip():
                    continue
                content = f"Tableau {table_index + 1}, page {page_number}:\n{table_text}"
                _insert_chunk(
                    document_id=document_id,
                    filename=source.name,
                    content_type="table",
                    page=page_number,
                    content=content,
                    metadata={
                        "document_id": document_id,
                        "table_index": table_index + 1,
                        "llamaindex": True,
                    },
                    text_embedding=encode_text(content),
                )
                counts["table_chunks"] += 1

    return {
        "document_id": document_id,
        "filename": source.name,
        **counts,
    }
