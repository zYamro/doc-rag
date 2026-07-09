"""FastAPI server exposing DocRAG over HTTP.

Endpoints:
  GET  /health
  GET  /info
  GET  /sources
  GET  /count
  POST /ingest      {paths: [...], recursive?: bool}
  POST /query       {question, top_k?, min_score?, stream?}
  POST /summarize   {path, max_length?}
  POST /process     {instruction, question?, top_k?}
  DELETE /source/{source}
  DELETE /clear
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..config import load_settings
from ..llm import LLMError
from ..pipeline import RAGPipeline


def _build_pipeline() -> RAGPipeline:
    settings = load_settings()
    return RAGPipeline(settings)


app = FastAPI(
    title="DocRAG API",
    description="Vectorize documents and query them with an OpenAI-compatible LLM.",
    version="0.1.0",
)


# ---------------------------------------------------------------- models
class IngestRequest(BaseModel):
    paths: list[str] = Field(..., min_length=1)
    recursive: bool = False


class QueryRequest(BaseModel):
    question: str
    top_k: int | None = None
    min_score: float | None = None
    stream: bool = False


class SummarizeRequest(BaseModel):
    path: str
    max_length: int = 512


class ProcessRequest(BaseModel):
    instruction: str
    question: str | None = None
    top_k: int | None = None


class SourceItem(BaseModel):
    source: str
    filename: str | None = None
    type: str | None = None
    score: float = 0.0


# ------------------------------------------------------------- endpoints
@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/info")
def info() -> dict[str, Any]:
    settings = load_settings()
    return {
        "llm": {
            "base_url": settings.llm.base_url,
            "model": settings.llm.model,
        },
        "embedding": {
            "backend": settings.embedding.backend,
            "model": settings.embedding.model,
            "dim": settings.embedding.dim,
        },
        "vector_store": {
            "type": settings.vector_store.type,
            "path": settings.vector_store.path,
        },
        "chunking": {
            "strategy": settings.chunking.strategy,
            "chunk_size": settings.chunking.chunk_size,
            "overlap": settings.chunking.overlap,
        },
        "retrieval": {
            "top_k": settings.retrieval.top_k,
            "min_score": settings.retrieval.min_score,
        },
    }


@app.get("/sources")
def sources() -> dict[str, Any]:
    rag = _build_pipeline()
    return {"sources": rag.list_sources(), "count": rag.count()}


@app.get("/count")
def count() -> dict[str, int]:
    rag = _build_pipeline()
    return {"count": rag.count()}


@app.post("/ingest")
def ingest(req: IngestRequest) -> dict[str, Any]:
    rag = _build_pipeline()
    result = rag.ingest(req.paths, recursive=req.recursive)
    return {
        "documents": result.documents,
        "chunks": result.chunks,
        "sources": result.sources,
        "errors": result.errors,
    }


@app.post("/query")
def query(req: QueryRequest):
    rag = _build_pipeline()
    if req.stream:
        def gen():
            try:
                for delta in rag.query_stream(
                    req.question, top_k=req.top_k, min_score=req.min_score
                ):
                    yield delta
            except LLMError as exc:
                yield f"\n[ERROR] {exc}"

        return StreamingResponse(gen(), media_type="text/plain")

    try:
        result = rag.query(req.question, top_k=req.top_k, min_score=req.min_score)
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    return {
        "question": result.question,
        "answer": result.answer,
        "sources": [
            {
                "source": s.source,
                "filename": s.metadata.get("filename"),
                "type": s.metadata.get("type"),
                "score": s.score,
                "text": s.text,
            }
            for s in result.sources
        ],
    }


@app.post("/summarize")
def summarize(req: SummarizeRequest) -> dict[str, Any]:
    rag = _build_pipeline()
    try:
        result = rag.summarize(req.path, max_length=req.max_length)
    except (LLMError, FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"summary": result.summary, "source": result.source}


@app.post("/process")
def process(req: ProcessRequest) -> dict[str, Any]:
    rag = _build_pipeline()
    try:
        result = rag.process(req.instruction, question=req.question, top_k=req.top_k)
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    return {
        "instruction": result.question,
        "answer": result.answer,
        "sources": [
            {
                "source": s.source,
                "filename": s.metadata.get("filename"),
                "score": s.score,
            }
            for s in result.sources
        ],
    }


@app.delete("/source/{source:path}")
def remove_source(source: str) -> dict[str, Any]:
    rag = _build_pipeline()
    n = rag.remove_source(source)
    return {"removed": n, "source": source}


@app.delete("/clear")
def clear() -> dict[str, str]:
    rag = _build_pipeline()
    rag.clear()
    return {"status": "cleared"}
