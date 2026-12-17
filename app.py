from pathlib import Path

import streamlit as st

from maintidoc.config import get_settings
from maintidoc.db import init_db
from maintidoc.ingestion import ingest_pdf
from maintidoc.rag import answer_question
from maintidoc.retrieval import list_documents


st.set_page_config(
    page_title="MaintiDoc",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main { background: #f5f7fb; }
    [data-testid="stSidebar"] { background: #10243e; color: white; }
    [data-testid="stSidebar"] * { color: white; }
    .maintidoc-card {
        background: white; border: 1px solid #e7edf5; border-radius: 14px;
        padding: 1.1rem; box-shadow: 0 6px 18px rgba(31,49,79,.07);
    }
    .citation { border-left: 4px solid #3b82f6; padding-left: 10px; margin: 8px 0; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def database_ready() -> str | None:
    try:
        init_db()
        return None
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"


with st.sidebar:
    st.title("🔧 MaintiDoc")
    st.caption("Assistant documentaire technique")
    st.divider()
    st.subheader("Corpus documentaire")
    db_error = database_ready()
    if db_error:
        st.error("Base PGVector indisponible")
        st.caption(db_error)
        documents = []
    else:
        try:
            documents = list_documents()
        except Exception:
            documents = []
        st.success(f"{len(documents)} document(s) indexé(s)")
        for document in documents:
            st.markdown(
                f"**{document['filename']}**  \n"
                f"{document['text_count']} textes · {document['table_count']} tableaux · "
                f"{document['image_count']} images"
            )
    st.divider()
    st.caption("LLM: Qwen 2.5 via Ollama")
    st.caption("Base locale PGVector")


st.title("MaintiDoc")
st.caption("Questions techniques sourcées sur des documents de maintenance")

tab_upload, tab_question, tab_documents = st.tabs(
    ["📄 Ingestion", "💬 Questions", "🗂️ Corpus"]
)

with tab_upload:
    col1, col2 = st.columns([2, 1])
    with col1:
        uploaded = st.file_uploader(
            "Importer un manuel PDF",
            type=["pdf"],
            accept_multiple_files=False,
        )
        if uploaded:
            settings = get_settings()
            saved = settings.upload_dir / uploaded.name
            saved.write_bytes(uploaded.getvalue())
            if st.button("Indexer le document", type="primary", use_container_width=True):
                if db_error:
                    st.error("PostgreSQL/PGVector doit être démarré avant l’ingestion.")
                else:
                    with st.spinner("Extraction du texte, des tableaux et des images..."):
                        try:
                            result = ingest_pdf(saved)
                            st.success(
                                f"{result['filename']} indexé : "
                                f"{result['text_chunks']} passages, "
                                f"{result['table_chunks']} tableaux, "
                                f"{result['image_chunks']} images"
                            )
                            st.cache_resource.clear()
                        except Exception as exc:
                            st.error(f"Échec de l’indexation : {type(exc).__name__}: {exc}")
    with col2:
        st.markdown(
            '<div class="maintidoc-card"><b>Formats analysés</b><br>• Texte PDF<br>'
            '• Tableaux<br>• Figures et photographies</div>',
            unsafe_allow_html=True,
        )
        st.info("Les réponses sont limitées au corpus autorisé. La création de tickets est prévue dans les étapes suivantes.")

with tab_question:
    col_query, col_options = st.columns([4, 1])
    with col_query:
        question = st.text_input(
            "Question technique",
            placeholder="Exemple : Quel est le principe du mécanisme d’attention décrit dans le document ?",
        )
    with col_options:
        modality = st.selectbox("Recherche", ["all", "text", "image"], index=0)
        top_k = st.slider("Sources", 1, 10, 5)

    if st.button("Analyser", type="primary", use_container_width=True) and question.strip():
        if db_error:
            st.error("PostgreSQL/PGVector doit être démarré.")
        else:
            with st.spinner("Recherche documentaire et génération locale..."):
                try:
                    result = answer_question(question, top_k=top_k, modality=modality)
                except Exception as exc:
                    st.error(f"Recherche impossible : {type(exc).__name__}: {exc}")
                else:
                    st.markdown('<div class="maintidoc-card">', unsafe_allow_html=True)
                    st.markdown("### Réponse")
                    st.write(result.answer)
                    if result.uncertainty:
                        st.warning(result.uncertainty)
                    st.markdown('</div>', unsafe_allow_html=True)

                    if result.citations:
                        st.markdown("### Références")
                        for citation in result.citations:
                            st.markdown(
                                f'<div class="citation"><b>{citation.document}</b> — '
                                f'page {citation.page or "n/a"} — {citation.content_type}<br>'
                                f'{citation.excerpt[:350].replace(chr(10), " ")}</div>',
                                unsafe_allow_html=True,
                            )

                            if citation.content_type == "image":
                                for document in documents:
                                    pass

with tab_documents:
    if db_error:
        st.warning("Démarrez PostgreSQL avant de consulter le corpus.")
    elif not documents:
        st.info("Aucun document indexé.")
    else:
        for document in documents:
            with st.expander(document["filename"], expanded=False):
                st.write(f"Document ID : `{document['document_id']}`")
                st.write(
                    f"Passages textuels : {document['text_count']}  "
                    f"| Tableaux : {document['table_count']}  "
                    f"| Images : {document['image_count']}"
                )
