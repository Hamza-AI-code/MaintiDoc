from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

from .config import get_settings
from .models import Answer, Citation
from .retrieval import RetrievedChunk, search_images, search_text


SYSTEM_PROMPT = """Vous êtes MaintiDoc, assistant technique documentaire.
Répondez uniquement à partir des extraits fournis.
Ne déclarez jamais un diagnostic garanti.
Pour toute conclusion de maintenance, présentez-la comme vérifiable dans la documentation.
Si le contexte est insuffisant, dites clairement qu'une clarification est nécessaire.
Citez chaque affirmation importante avec [Document, page X].
Ne créez aucun ticket et ne pilotez aucun équipement."""


@tool
def search_documentation(query: str, top_k: int = 5) -> str:
    """Recherche les passages textuels et tableaux pertinents dans les documents indexés."""
    chunks = search_text(query, top_k)
    if not chunks:
        return "Aucun passage documentaire trouvé."
    return "\n\n".join(
        f"[{chunk.document}, page {chunk.page or 'n/a'}, {chunk.content_type}] "
        f"{chunk.content}"
        for chunk in chunks
    )


@tool
def search_visual_content(query: str, top_k: int = 3) -> str:
    """Recherche les figures et photographies pertinentes à partir de leur description ou contenu visuel CLIP."""
    chunks = search_images(query, top_k)
    if not chunks:
        return "Aucune image indexée pertinente trouvée."
    return "\n\n".join(
        f"[{chunk.document}, page {chunk.page or 'n/a'}, image] "
        f"{chunk.content} (image: {chunk.metadata.get('image_path', 'non disponible')})"
        for chunk in chunks
    )


def _format_context(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "Aucun contexte récupéré."
    return "\n\n".join(
        f"[{index + 1}] {chunk.document}, page {chunk.page or 'n/a'}, "
        f"{chunk.content_type}\n{chunk.content}"
        for index, chunk in enumerate(chunks)
    )


def answer_question(question: str, top_k: int = 5, modality: str = "all") -> Answer:
    text_chunks = search_text(question, top_k)
    image_chunks = search_images(question, min(3, top_k)) if modality in {"image", "all"} else []

    combined = text_chunks + image_chunks
    deduplicated: dict[tuple[str, int | None, str], RetrievedChunk] = {}
    for chunk in combined:
        key = (chunk.document, chunk.page, chunk.content)
        if key not in deduplicated or chunk.score > deduplicated[key].score:
            deduplicated[key] = chunk
    chunks = sorted(deduplicated.values(), key=lambda item: item.score, reverse=True)[:top_k]

    context = _format_context(chunks)
    settings = get_settings()
    llm = ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=0.1,
    )
    try:
        response = llm.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=f"Question:\n{question}\n\nContexte:\n{context}"),
        ])
        answer_text = str(response.content).strip()
    except Exception as exc:
        answer_text = (
            "Je ne peux pas générer la réponse : Ollama n’est pas disponible "
            f"(erreur: {type(exc).__name__}). Les passages récupérés sont indiqués ci-dessous."
        )

    citations = [
        Citation(
            document=chunk.document,
            page=chunk.page,
            content_type=(
                "image" if chunk.content_type == "image"
                else "table" if chunk.content_type == "table"
                else "text"
            ),
            excerpt=chunk.content[:500],
        )
        for chunk in chunks
    ]
    uncertainty = None
    if not chunks:
        uncertainty = "Aucun contenu pertinent n’a été retrouvé dans l’index."
    return Answer(answer=answer_text, citations=citations, uncertainty=uncertainty)

