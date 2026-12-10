from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langchain_ollama import ChatOllama

from .config import settings
from .indexing import retrieve_manual
from .tickets import create_ticket_draft
from .vision import search_visuals_by_text

SYSTEM_PROMPT = """Tu es MaintiDoc, un assistant documentaire pour les techniciens de maintenance.

RÈGLES IMPÉRATIVES :
- Utilise les outils de recherche pour toute question technique liée au document.
- Fonde les réponses uniquement sur les extraits retournés par les outils. N'invente ni procédure, ni code défaut, ni valeur, ni référence.
- Cite les sources avec le numéro de page, par exemple [document.pdf, p. 4]. Si la source ne permet pas de conclure, dis-le clairement.
- Le document de démonstration « Attention Is All You Need » est un article de recherche en IA, pas un manuel de maintenance. Ne le présente jamais comme un manuel de machine.
- Une photo et une similarité CLIP ne suffisent pas à identifier avec certitude un voyant, une panne ou un composant.
- Ne donne pas de consigne pour piloter, démarrer, arrêter, ouvrir, réparer ou contourner un équipement. Ne remplace pas un technicien habilité.
- Si la demande implique une action dangereuse ou une incertitude de sécurité, recommande de suivre la procédure officielle et de faire vérifier sur place par un technicien habilité.
- Tu peux préparer un brouillon de ticket uniquement si l'utilisateur le demande. Le brouillon doit rester « À VALIDER » : ne prétends jamais qu'un ticket a été envoyé ou créé dans une GMAO.
- Réponds en français, clairement et sans extrapolation.
"""


def build_tools(document_id: str) -> list[BaseTool]:
    @tool("search_technical_document")
    def search_technical_document(query: str) -> str:
        """Recherche dans le texte et les tableaux du PDF indexé. Utilise cet outil pour trouver des informations textuelles vérifiables."""
        results = retrieve_manual(document_id, query, top_k=5)
        if not results:
            return "Aucun passage textuel pertinent n'a été retrouvé dans le document."
        blocks = []
        for index, item in enumerate(results, start=1):
            blocks.append(
                f"[S{index} | {item['source_filename']} | p. {item['page_number']} | {item['content_type']} | score {item['score']:.3f}]\n"
                f"{item['text'][:1800]}"
            )
        return "\n\n".join(blocks)

    @tool("search_document_visuals")
    def search_document_visuals(query: str) -> str:
        """Recherche des pages, schémas et images du PDF avec CLIP. Retourne les pages et les descriptions disponibles."""
        results = search_visuals_by_text(document_id, query, limit=5)
        if not results:
            return "Aucun visuel pertinent n'a été retrouvé."
        return "\n".join(
            f"[Visuel | p. {item['page_number']} | similarité {item['similarity']:.3f}] "
            f"{item['caption']} | fichier local: {item['file_path']}"
            for item in results
        )

    @tool("prepare_maintenance_ticket_draft")
    def prepare_maintenance_ticket_draft(
        machine: str,
        description: str,
        priority: str = "normale",
        evidence: str = "",
    ) -> str:
        """Prépare un brouillon local de ticket à valider par un humain. Ne crée aucun ticket dans une GMAO."""
        draft = create_ticket_draft(machine, description, priority, evidence)
        return json.dumps(
            {
                "ticket_id": draft["ticket_id"],
                "status": draft["status"],
                "human_validation_required": True,
                "external_submission": False,
                "file_path": draft["file_path"],
                "notice": draft["notice"],
            },
            ensure_ascii=False,
        )

    return [
        search_technical_document,
        search_document_visuals,
        prepare_maintenance_ticket_draft,
    ]


def _message_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def run_agent(document_id: str, question: str, max_tool_rounds: int = 4) -> dict[str, Any]:
    """A small transparent LangChain tool-calling loop around a local Ollama model."""
    tools = build_tools(document_id)
    tool_map = {item.name: item for item in tools}
    llm = ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=0,
    )
    llm_with_tools = llm.bind_tools(tools)
    messages: list[Any] = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=question),
    ]
    tool_events: list[dict[str, str]] = []
    final_answer = ""

    for _ in range(max_tool_rounds):
        ai_message = llm_with_tools.invoke(messages)
        messages.append(ai_message)
        tool_calls = getattr(ai_message, "tool_calls", []) or []
        if not tool_calls:
            final_answer = _message_content_to_text(ai_message.content)
            break

        for tool_call in tool_calls:
            tool_name = tool_call.get("name", "")
            tool_args = tool_call.get("args", {}) or {}
            tool_id = tool_call.get("id") or f"call_{len(tool_events) + 1}"
            selected_tool = tool_map.get(tool_name)
            if selected_tool is None:
                tool_result = f"Outil inconnu : {tool_name}"
            else:
                try:
                    tool_result = selected_tool.invoke(tool_args)
                except Exception as exc:
                    tool_result = (
                        f"Erreur pendant l'exécution de {tool_name}: "
                        f"{type(exc).__name__}: {str(exc)[:400]}"
                    )
            tool_events.append({"tool": tool_name, "result": str(tool_result)})
            messages.append(ToolMessage(content=str(tool_result), tool_call_id=tool_id))

    # Fallback: some local model tags may not support native tool calling reliably.
    # In that case, retrieve evidence directly and ask the same model to answer from it.
    if not tool_events:
        fallback = retrieve_manual(document_id, question, top_k=5)
        evidence = "\n\n".join(
            f"[{item['source_filename']}, p. {item['page_number']}, {item['content_type']}]\n{item['text'][:1800]}"
            for item in fallback
        ) or "Aucun extrait pertinent trouvé."
        fallback_messages = [
            SystemMessage(content=SYSTEM_PROMPT + "\nTu reçois ci-dessous les extraits retrouvés. Réponds avec leurs références de pages."),
            HumanMessage(content=f"Question : {question}\n\nEXTRAITS :\n{evidence}"),
        ]
        answer_message = llm.invoke(fallback_messages)
        final_answer = _message_content_to_text(answer_message.content)
        tool_events.append({"tool": "fallback_retrieval", "result": evidence})

    if not final_answer and tool_events:
        try:
            summary_message = llm.invoke(messages)
            final_answer = _message_content_to_text(summary_message.content)
        except Exception:
            final_answer = "Je n'ai pas pu produire une réponse finale. Consulte les résultats des outils ci-dessous et réessaie avec une question plus précise."

    if not final_answer:
        final_answer = "Je n'ai pas pu produire une réponse. Consulte les extraits retrouvés et réessaie avec une question plus précise."

    return {"answer": final_answer, "tool_events": tool_events}
