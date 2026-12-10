from __future__ import annotations

import sys
from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from maintidoc.agent import run_agent
from maintidoc.config import settings
from maintidoc.database import ensure_database, get_document, list_documents
from maintidoc.indexing import ingest_pdf
from maintidoc.pdf_ingestion import make_document_id, safe_filename
from maintidoc.tickets import list_ticket_drafts
from maintidoc.vision import caption_image, search_visuals_by_image

st.set_page_config(
    page_title="MaintiDoc — Assistant de maintenance",
    page_icon="🛠️",
    layout="wide",
)

st.title("🛠️ MaintiDoc")
st.caption("Assistant documentaire multimodal • RAG • CLIP • PGVector • LangChain / Ollama")
st.info(
    "MaintiDoc aide à retrouver et comprendre la documentation. Il ne pilote aucun équipement "
    "et ne remplace pas un technicien habilité. Toute action et tout ticket nécessitent une validation humaine."
)


def index_file(pdf_bytes: bytes, filename: str, use_blip: bool) -> None:
    document_id = make_document_id(pdf_bytes)
    destination = settings.upload_dir / f"{document_id}_{safe_filename(filename)}"
    destination.write_bytes(pdf_bytes)
    with st.spinner("Extraction du PDF et indexation dans PGVector…"):
        result = ingest_pdf(
            pdf_path=destination,
            document_id=document_id,
            original_filename=filename,
            use_blip_captions=use_blip,
        )
    if result["already_indexed"]:
        st.success(f"Document déjà indexé : {result['filename']} ({result['page_count']} pages).")
    else:
        st.success(
            f"Indexation terminée : {result['page_count']} pages, "
            f"{result['text_chunks']} nœuds texte/tableaux et "
            f"{result['visuals_indexed']} visuels indexés avec CLIP."
        )


# Database is required for both LlamaIndex and CLIP vector search.
try:
    ensure_database()
except Exception as exc:
    st.error(
        "Connexion à PostgreSQL/pgvector impossible. Lance d'abord `docker compose up -d`, "
        "vérifie le fichier .env, puis recharge la page."
    )
    st.code(f"{type(exc).__name__}: {exc}")
    st.stop()

with st.sidebar:
    st.header("1. Documents")
    st.caption("Charge un PDF ou teste le document inclus dans le ZIP.")
    uploaded_pdf = st.file_uploader("Importer un manuel PDF", type=["pdf"], key="pdf_uploader")
    caption_enabled = st.checkbox(
        "Générer des descriptions d'images avec BLIP",
        value=False,
        help="Désactivé par défaut pour limiter la mémoire utilisée. L'index CLIP reste actif.",
    )
    st.session_state["blip_caption_enabled"] = caption_enabled
    if st.button("Indexer le PDF importé", disabled=uploaded_pdf is None, use_container_width=True):
        try:
            index_file(uploaded_pdf.getvalue(), uploaded_pdf.name, caption_enabled)
            st.rerun()
        except Exception as exc:
            st.error(f"Échec de l'indexation : {type(exc).__name__}: {exc}")

    sample_pdf = ROOT / "data" / "examples" / "attention_is_all_you_need.pdf"
    if sample_pdf.exists() and st.button("Indexer le PDF de démonstration", use_container_width=True):
        try:
            index_file(sample_pdf.read_bytes(), sample_pdf.name, caption_enabled)
            st.rerun()
        except Exception as exc:
            st.error(f"Échec de l'indexation : {type(exc).__name__}: {exc}")

    st.divider()
    st.header("2. Modèles locaux")
    st.write(f"**LLM :** `{settings.ollama_model}`")
    st.write(f"**Embeddings :** `{settings.text_embed_model}`")
    st.write(f"**CLIP images :** `{settings.clip_image_model}`")
    st.write(f"**CLIP texte :** `{settings.clip_text_model}`")
    st.caption("Les modèles Hugging Face sont téléchargés au premier usage.")

try:
    documents = list_documents()
except Exception as exc:
    st.error(f"Impossible de lire la liste des documents : {exc}")
    st.stop()

if not documents:
    st.warning("Aucun document indexé. Utilise le bouton « Indexer le PDF de démonstration » dans la barre latérale pour commencer.")
    st.markdown("### Ce que contient le prototype")
    st.markdown(
        "- Extraction du texte et des tableaux avec PyMuPDF et pdfplumber.\n"
        "- Découpage et embeddings multilingues avec LlamaIndex.\n"
        "- Stockage vectoriel dans PostgreSQL / pgvector.\n"
        "- Recherche visuelle CLIP et descriptions BLIP facultatives.\n"
        "- Sélection d'outils LangChain avec Qwen via Ollama."
    )
    st.stop()

labels = {
    item["document_id"]: f"{item['filename']} — {item['page_count']} page(s)"
    for item in documents
}
selected_id = st.selectbox(
    "Document actif",
    options=list(labels.keys()),
    format_func=lambda value: labels.get(value, value),
)
selected_record = get_document(selected_id)
if selected_record and selected_record["filename"].lower() == "attention_is_all_you_need.pdf":
    st.warning("Le document actif est un article de recherche sur l’IA, pas un manuel de maintenance. Il sert uniquement à tester l’extraction et la recherche documentaire.")

st.subheader("3. Poser une question")
st.caption("Exemple : « Résume le contenu de la page 3 et retrouve le schéma d'architecture. »")
photo_file = st.file_uploader(
    "Photo facultative (recherche de pages visuellement proches)",
    type=["png", "jpg", "jpeg", "webp"],
    key="photo_uploader",
)
question = st.chat_input("Pose ta question sur le document…")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

for entry in st.session_state.chat_history:
    with st.chat_message("user"):
        st.markdown(entry["question"])
    with st.chat_message("assistant"):
        st.markdown(entry["answer"])
        if entry.get("tool_names"):
            with st.expander("Outils utilisés par l'agent"):
                st.write(", ".join(entry["tool_names"]))

if question:
    with st.chat_message("user"):
        st.markdown(question)
    enriched_question = question
    visual_results = []
    if photo_file is not None:
        try:
            photo = Image.open(BytesIO(photo_file.getvalue())).convert("RGB")
            st.image(photo, caption="Photo fournie", width=260)
            with st.spinner("Analyse descriptive et recherche visuelle…"):
                if st.session_state.get("blip_caption_enabled", False):
                    try:
                        photo_caption = caption_image(photo)
                        enriched_question += f"\n\nDescription automatique approximative de la photo : {photo_caption}"
                        st.caption(f"Description BLIP indicative : {photo_caption}")
                    except Exception as caption_error:
                        st.caption(f"Description automatique indisponible : {caption_error}")
                else:
                    st.caption("BLIP est désactivé : la photo est utilisée uniquement pour la recherche de similarité CLIP.")
                visual_results = search_visuals_by_image(selected_id, photo, limit=4)
            if visual_results:
                st.markdown("**Pages du document visuellement proches :**")
                cols = st.columns(min(4, len(visual_results)))
                for col, result in zip(cols, visual_results):
                    with col:
                        image_path = Path(result["file_path"])
                        if image_path.exists():
                            st.image(str(image_path), use_container_width=True)
                        st.caption(f"p. {result['page_number']} · {result['similarity']:.2f}")
                        st.text(result["caption"][:160])
                enriched_question += "\n\nPages visuellement proches retrouvées : " + "; ".join(
                    f"page {item['page_number']} ({item['caption']})" for item in visual_results
                )
        except Exception as exc:
            st.warning(f"La photo n'a pas pu être analysée : {type(exc).__name__}: {exc}")

    with st.chat_message("assistant"):
        with st.spinner("L'agent consulte le document et sélectionne ses outils…"):
            try:
                result = run_agent(selected_id, enriched_question)
                answer = result["answer"]
                tool_names = [item["tool"] for item in result["tool_events"]]
            except Exception as exc:
                answer = (
                    "Une erreur est survenue pendant la génération. Vérifie qu'Ollama est lancé "
                    "et que le modèle configuré est installé.\n\n"
                    f"Détail : `{type(exc).__name__}: {exc}`"
                )
                tool_names = []
        st.markdown(answer)
        if tool_names:
            with st.expander("Outils utilisés par l'agent et résultats"):
                st.write(", ".join(tool_names))
                for event in result.get("tool_events", []):
                    st.markdown(f"**{event['tool']}**")
                    st.text(event["result"][:5000])
        st.caption("Vérifie toujours les références dans le document original avant toute décision technique.")

    st.session_state.chat_history.append(
        {"question": question, "answer": answer, "tool_names": tool_names}
    )

st.divider()
st.subheader("4. Brouillons de tickets — validation humaine obligatoire")
st.caption(
    "L'agent peut préparer un brouillon local. Cette opération n'envoie rien et ne crée aucun ticket dans une GMAO."
)
ticket_drafts = list_ticket_drafts()
if ticket_drafts:
    for draft in ticket_drafts[:10]:
        with st.expander(f"{draft['ticket_id']} — {draft['status']} — {draft['machine']}"):
            st.json({key: value for key, value in draft.items() if key != "file_path"})
            confirm_download = st.checkbox(
                "J'ai relu ce brouillon et je confirme son export local",
                key=f"confirm_{draft['ticket_id']}",
            )
            path = Path(draft["file_path"])
            if confirm_download and path.exists():
                st.download_button(
                    "Exporter le brouillon JSON",
                    data=path.read_bytes(),
                    file_name=path.name,
                    mime="application/json",
                    key=f"download_{draft['ticket_id']}",
                )
else:
    st.write("Aucun brouillon de ticket pour le moment.")

with st.expander("À propos du PDF de démonstration"):
    st.write(
        "« Attention Is All You Need » est un article de recherche sur l'architecture Transformer. "
        "Il sert à tester l'extraction de texte, de tableaux et de schémas ; ce n'est pas un manuel "
        "de machine et il ne contient pas les procédures nécessaires pour diagnostiquer un voyant industriel."
    )

st.caption("MaintiDoc — prototype pédagogique. Aucun pilotage d'équipement, aucune action réelle dans une GMAO.")
