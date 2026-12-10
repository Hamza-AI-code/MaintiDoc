from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import fitz
import pdfplumber
from llama_index.core import Document

from .config import settings


def make_document_id(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()[:20]


def safe_filename(filename: str) -> str:
    name = Path(filename).name
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    return name or "document.pdf"


def _table_to_text(table: list[list[Any]]) -> str:
    rows: list[str] = []
    for row in table:
        cells = [" ".join(str(cell or "").split()) for cell in row]
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def extract_pdf(pdf_path: str | Path, document_id: str) -> tuple[list[Document], list[dict[str, Any]], int]:
    """Extract page text, detected tables, embedded images and page snapshots.

    Page snapshots are intentional: technical diagrams in PDFs are often vector
    drawings rather than embedded raster images. Rendering a page preserves them.
    """
    pdf_path = Path(pdf_path)
    output_dir = settings.processed_dir / document_id
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    documents: list[Document] = []
    visual_items: list[dict[str, Any]] = []

    pdf = fitz.open(pdf_path)
    page_count = len(pdf)

    for page_index, page in enumerate(pdf):
        page_number = page_index + 1
        page_text = page.get_text("text").strip()
        if page_text:
            documents.append(
                Document(
                    text=page_text,
                    metadata={
                        "source_filename": pdf_path.name,
                        "page_number": page_number,
                        "content_type": "text",
                        "document_id": document_id,
                    },
                )
            )

        # A rendered page also captures vector diagrams and charts.
        page_image_path = image_dir / f"page_{page_number:03d}.png"
        pix = page.get_pixmap(matrix=fitz.Matrix(1.35, 1.35), alpha=False)
        pix.save(page_image_path)
        visual_items.append(
            {
                "file_path": str(page_image_path.resolve()),
                "page_number": page_number,
                "visual_kind": "page_snapshot",
                "metadata": {"source_filename": pdf_path.name},
            }
        )

        # Keep original embedded images as separate visual records as well.
        seen_xrefs: set[int] = set()
        for image_info in page.get_images(full=True):
            xref = int(image_info[0])
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)
            try:
                image_data = pdf.extract_image(xref)
                extension = image_data.get("ext", "png")
                image_path = image_dir / f"page_{page_number:03d}_embedded_{xref}.{extension}"
                image_path.write_bytes(image_data["image"])
                visual_items.append(
                    {
                        "file_path": str(image_path.resolve()),
                        "page_number": page_number,
                        "visual_kind": "embedded_image",
                        "metadata": {"source_filename": pdf_path.name, "xref": xref},
                    }
                )
            except Exception:
                # A damaged or unsupported embedded image must not stop PDF text ingestion.
                continue

    pdf.close()

    # Table extraction is independent from text extraction; it preserves table rows
    # as searchable text in the LlamaIndex index.
    with pdfplumber.open(pdf_path) as plumber_pdf:
        for page_index, page in enumerate(plumber_pdf.pages):
            try:
                tables = page.extract_tables() or []
            except Exception:
                tables = []
            for table_index, table in enumerate(tables, start=1):
                table_text = _table_to_text(table)
                if not table_text.strip():
                    continue
                documents.append(
                    Document(
                        text=f"Tableau {table_index} — page {page_index + 1}\n{table_text}",
                        metadata={
                            "source_filename": pdf_path.name,
                            "page_number": page_index + 1,
                            "content_type": "table",
                            "table_number": table_index,
                            "document_id": document_id,
                        },
                    )
                )

    return documents, visual_items, page_count
