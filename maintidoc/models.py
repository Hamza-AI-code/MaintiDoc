from typing import Literal

from pydantic import BaseModel, Field


class Citation(BaseModel):
    document: str
    page: int | None = None
    content_type: Literal["text", "table", "image"]
    excerpt: str


class Answer(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    uncertainty: str | None = None
    clarification: str | None = None


class QueryRequest(BaseModel):
    question: str = Field(min_length=3)
    top_k: int = Field(default=5, ge=1, le=20)
    modality: Literal["text", "image", "all"] = "all"


class IngestResponse(BaseModel):
    document_id: str
    filename: str
    text_chunks: int
    table_chunks: int
    image_chunks: int

