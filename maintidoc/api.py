from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from .config import get_settings
from .db import init_db
from .ingestion import ingest_pdf
from .models import Answer, IngestResponse, QueryRequest
from .rag import answer_question
from .retrieval import list_documents

app = FastAPI(
    title="MaintiDoc API",
    version="0.1.0",
    description="API RAG textuel et multimodal pour MaintiDoc.",
)


@app.on_event("startup")
def startup() -> None:
    try:
        init_db()
    except Exception:
        # The API remains healthy; the health endpoint exposes database readiness.
        pass


@app.get("/health")
def health() -> dict:
    try:
        list_documents()
        database = "ok"
    except Exception as exc:
        database = f"unavailable: {type(exc).__name__}"
    return {"status": "ok", "database": database}


@app.post("/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile = File(...)) -> IngestResponse:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Le fichier doit être un PDF.")
    settings = get_settings()
    destination = settings.upload_dir / Path(file.filename).name
    destination.write_bytes(await file.read())
    try:
        result = ingest_pdf(destination)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Échec d’ingestion: {exc}") from exc
    return IngestResponse(**result)


@app.post("/query", response_model=Answer)
def query(request: QueryRequest) -> Answer:
    return answer_question(
        request.question,
        top_k=request.top_k,
        modality=request.modality,
    )


@app.get("/documents")
def documents() -> list[dict]:
    try:
        return list_documents()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Base indisponible: {exc}") from exc
