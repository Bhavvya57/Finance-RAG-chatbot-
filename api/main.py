"""
FastAPI backend for Reliance Financial Reports RAG System.
Exposes /health, /stats, /ingest, and /ask endpoints.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, List

from rag import ask, get_stats
from ingest import run_ingestion

app = FastAPI(
    title="Reliance Financial Reports RAG API",
    description="API for indexing and querying Reliance Industries financial report documents.",
    version="1.0.0",
)


class QuestionRequest(BaseModel):
    question: str = Field(..., example="What was the consolidated revenue for Reliance in Q3 FY2025-26?")
    top_k: Optional[int] = Field(6, ge=1, le=20, example=6)


class SourceItem(BaseModel):
    file: str
    page: int
    text: str


class AnswerResponse(BaseModel):
    answer: str
    sources: List[SourceItem]


@app.get("/health", summary="Health Check")
def health():
    return {"status": "ok"}


@app.get("/stats", summary="System Stats")
def stats():
    try:
        return get_stats()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/ingest", summary="Ingest Reliance PDFs")
def ingest_documents():
    try:
        result = run_ingestion()
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/ask", response_model=AnswerResponse, summary="Ask a Question")
def answer_question(payload: QuestionRequest):
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question string cannot be empty.")
    try:
        answer_text, sources = ask(payload.question.strip(), top_k=payload.top_k or 6)
        return AnswerResponse(
            answer=answer_text,
            sources=[SourceItem(file=s["file"], page=s["page"], text=s["text"]) for s in sources]
        )
    except FileNotFoundError as fnf:
        raise HTTPException(status_code=404, detail=str(fnf))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
