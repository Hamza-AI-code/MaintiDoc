from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.postgres import PGVectorStore

from .config import settings
from .database import ensure_database, get_document, register_document
from .pdf_ingestion import extract_pdf
from .vision import index_visuals


def _text_table_name(document_id: str) -> str:
    # Use a deterministic, SQL-safe name for each uploaded PDF.
    return f"maintidoc_text_{document_id}"


@lru_cache(maxsize=1)
def get_embed_model() -> HuggingFaceEmbedding:
    return HuggingFaceEmbedding(
        model_name=settings.text_embed_model,
        device=settings.device if settings.device in {"cpu", "cuda"} else "cpu",
        normalize=True,
    )


def get_vector_store(table_name: str) -> PGVectorStore:
    return PGVectorStore.from_params(
        **settings.db_parts,
        table_name=table_name,
        embed_dim=settings.text_embed_dim,
    )


def ingest_pdf(
    pdf_path: str | Path,
    document_id: str,
    original_filename: str,
    use_blip_captions: bool = False,
) -> dict[str, Any]:
    """Ingest one PDF into LlamaIndex/PGVector and CLIP/pgvector."""
    ensure_database()
    existing = get_document(document_id)
    if existing:
        return {
            "already_indexed": True,
            "document_id": document_id,
            "filename": existing["filename"],
            "page_count": existing["page_count"],
            "text_chunks": None,
            "visuals_indexed": None,
        }

    documents, visual_items, page_count = extract_pdf(pdf_path, document_id)
    if not documents:
        raise ValueError(
            "Aucun texte ou tableau extractible n'a été trouvé. Ce prototype ne fait pas encore d'OCR sur les PDF scannés."
        )

    # Create CLIP vectors first, then also represent each generated/fallback caption
    # as a LlamaIndex Document so captions can be found by ordinary text RAG.
    visual_records = index_visuals(
        document_id=document_id,
        visual_items=visual_items,
        use_blip=use_blip_captions,
    )
    for visual in visual_records:
        documents.append(
            Document(
                text=f"Description visuelle de la page {visual['page_number']} : {visual['caption']}",
                metadata={
                    "source_filename": original_filename,
                    "page_number": visual["page_number"],
                    "content_type": "image_caption",
                    "visual_kind": visual["visual_kind"],
                    "image_path": visual["file_path"],
                    "document_id": document_id,
                },
            )
        )

    embed_model = get_embed_model()
    Settings.embed_model = embed_model
    splitter = SentenceSplitter(chunk_size=700, chunk_overlap=100)

    text_table = _text_table_name(document_id)
    vector_store = get_vector_store(text_table)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        transformations=[splitter],
        embed_model=embed_model,
        show_progress=True,
    )
    # Accessing docstore nodes provides a count for the ingestion summary.
    chunk_count = len(index.docstore.docs)
    visuals_indexed = len(visual_records)
    register_document(
        document_id=document_id,
        filename=original_filename,
        table_name=text_table,
        page_count=page_count,
    )

    return {
        "already_indexed": False,
        "document_id": document_id,
        "filename": original_filename,
        "page_count": page_count,
        "text_chunks": chunk_count,
        "visuals_indexed": visuals_indexed,
    }


def load_index(document_id: str) -> VectorStoreIndex:
    record = get_document(document_id)
    if not record:
        raise ValueError("Ce document n'a pas encore été indexé.")
    embed_model = get_embed_model()
    Settings.embed_model = embed_model
    vector_store = get_vector_store(record["table_name"])
    return VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        embed_model=embed_model,
    )


def retrieve_manual(document_id: str, query: str, top_k: int = 5) -> list[dict[str, Any]]:
    index = load_index(document_id)
    retriever = index.as_retriever(similarity_top_k=top_k)
    nodes = retriever.retrieve(query)
    results: list[dict[str, Any]] = []
    for node_with_score in nodes:
        node = node_with_score.node
        metadata = node.metadata or {}
        results.append(
            {
                "text": node.get_content(),
                "page_number": metadata.get("page_number", "?"),
                "content_type": metadata.get("content_type", "text"),
                "source_filename": metadata.get("source_filename", "document.pdf"),
                "score": float(node_with_score.score or 0.0),
            }
        )
    return results
