"""
FastAPI backend for the RAG Document Q&A System.

Endpoints:
  GET   /health              – liveness check
  POST  /upload              – upload document files
  POST  /ingest              – process docs → chunks → FAISS index
  POST  /ask                 – ask a question
  GET   /documents           – list uploaded documents
  DELETE /documents/{name}   – remove a document
"""

from __future__ import annotations

import os
import shutil
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.loader import DocumentLoader
from src.splitter import TextSplitter
from src.embeddings import EmbeddingModel
from src.vectordb import VectorDatabase
from src.rag_pipeline import RAGPipeline
from src.utils import (
    logger,
    DATA_RAW_DIR,
    SUPPORTED_EXTENSIONS,
    ensure_directories,
    get_file_extension,
)

# ── Bootstrap ───────────────────────────────────────────────────────────────
ensure_directories()

app = FastAPI(
    title="RAG Document Q&A API",
    description="Upload documents and ask questions — powered by RAG",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Singletons (created lazily on first request) ───────────────────────────
_embedding_model: EmbeddingModel | None = None
_vector_db: VectorDatabase | None = None
_rag: RAGPipeline | None = None


def _get_rag() -> RAGPipeline:
    """Return (and lazily initialise) the global RAGPipeline.

    Re-uses the embedding model / vector DB that ingestion may have
    already created, so we never load them twice.
    """
    global _embedding_model, _vector_db, _rag
    if _rag is None:
        if _embedding_model is None:
            _embedding_model = EmbeddingModel()
        if _vector_db is None:
            _vector_db = VectorDatabase(embedding_model=_embedding_model)
        _rag = RAGPipeline(
            embedding_model=_embedding_model,
            vector_db=_vector_db,
        )
    return _rag


# ── Pydantic schemas ───────────────────────────────────────────────────────
class QuestionRequest(BaseModel):
    question: str


class AnswerResponse(BaseModel):
    question: str
    answer: str
    sources: list


class IngestResponse(BaseModel):
    message: str
    documents_loaded: int
    chunks_created: int


class DocumentInfo(BaseModel):
    filename: str
    size_bytes: int


# ── Routes ──────────────────────────────────────────────────────────────────
@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/upload")
async def upload_documents(files: List[UploadFile] = File(...)):
    """Save one or more uploaded files to data/raw/."""
    saved: list[str] = []
    for f in files:
        ext = get_file_extension(f.filename or "")
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {ext}. Supported: {SUPPORTED_EXTENSIONS}",
            )
        dest = os.path.join(DATA_RAW_DIR, f.filename)
        with open(dest, "wb") as buf:
            shutil.copyfileobj(f.file, buf)
        saved.append(f.filename)
        logger.info("Saved uploaded file: %s", f.filename)
    return {"message": f"Uploaded {len(saved)} file(s)", "files": saved}


@app.post("/ingest", response_model=IngestResponse)
def ingest_documents():
    """Load all docs from data/raw/, chunk, embed, and build FAISS index.

    Only loads the embedding model — the LLM is NOT initialised here,
    which makes ingestion significantly faster.
    """
    loader = DocumentLoader()
    documents = loader.load_directory()
    if not documents:
        raise HTTPException(
            status_code=404,
            detail="No documents found in data/raw/. Upload files first.",
        )

    splitter = TextSplitter()
    chunks = splitter.split_documents(documents)

    # Use a standalone embedding model + vector DB so we don't
    # trigger the heavy LLM load during ingestion.
    global _embedding_model, _vector_db
    if _embedding_model is None:
        _embedding_model = EmbeddingModel()
    if _vector_db is None:
        _vector_db = VectorDatabase(embedding_model=_embedding_model)

    _vector_db.create_from_documents(chunks)
    _vector_db.save()

    return IngestResponse(
        message="Documents ingested successfully",
        documents_loaded=len(documents),
        chunks_created=len(chunks),
    )


@app.post("/ask", response_model=AnswerResponse)
def ask_question(req: QuestionRequest):
    """Ask a question against the ingested documents."""
    pipeline = _get_rag()
    try:
        result = pipeline.ask(req.question)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return AnswerResponse(**result)


@app.get("/documents", response_model=List[DocumentInfo])
def list_documents():
    """List all uploaded documents."""
    docs: list[DocumentInfo] = []
    if os.path.exists(DATA_RAW_DIR):
        for fname in sorted(os.listdir(DATA_RAW_DIR)):
            fpath = os.path.join(DATA_RAW_DIR, fname)
            if os.path.isfile(fpath) and get_file_extension(fpath) in SUPPORTED_EXTENSIONS:
                docs.append(
                    DocumentInfo(filename=fname, size_bytes=os.path.getsize(fpath))
                )
    return docs


@app.delete("/documents/{filename}")
def delete_document(filename: str):
    """Delete a single uploaded document."""
    fpath = os.path.join(DATA_RAW_DIR, filename)
    if not os.path.exists(fpath):
        raise HTTPException(status_code=404, detail="File not found")
    os.remove(fpath)
    return {"message": f"Deleted {filename}"}


# ── Dev entry‑point ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
