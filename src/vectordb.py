"""
Vector database module — stores and retrieves document embeddings
using Facebook AI Similarity Search (FAISS).
"""

from __future__ import annotations

import os
from typing import List, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from src.embeddings import EmbeddingModel
from src.utils import logger, VECTOR_STORE_DIR, RETRIEVAL_TOP_K


class VectorDatabase:
    """Manages a FAISS index: create, persist, load, and query."""

    def __init__(
        self,
        embedding_model: EmbeddingModel | None = None,
        persist_directory: str = VECTOR_STORE_DIR,
    ) -> None:
        self.persist_directory = persist_directory
        self.embedding_model = embedding_model or EmbeddingModel()
        self.embeddings = self.embedding_model.get_embeddings()
        self.vectorstore: Optional[FAISS] = None

    # ── Index creation ──────────────────────────────────────────────────
    def create_from_documents(self, documents: List[Document]) -> FAISS:
        """Build a brand‑new FAISS index from *documents*."""
        logger.info("Creating FAISS index from %d chunk(s) …", len(documents))
        self.vectorstore = FAISS.from_documents(documents, self.embeddings)
        logger.info("FAISS index created successfully")
        return self.vectorstore

    def add_documents(self, documents: List[Document]) -> None:
        """Append *documents* to an existing index, or create one."""
        if self.vectorstore is None:
            self.create_from_documents(documents)
        else:
            self.vectorstore.add_documents(documents)
            logger.info("Added %d chunk(s) to existing index", len(documents))

    # ── Persistence ─────────────────────────────────────────────────────
    def save(self, directory: str | None = None) -> None:
        """Persist the FAISS index to disk."""
        directory = directory or self.persist_directory
        os.makedirs(directory, exist_ok=True)
        if self.vectorstore is None:
            raise ValueError("No vector store to save — create or load one first.")
        self.vectorstore.save_local(directory)
        logger.info("FAISS index saved to %s", directory)

    def load(self, directory: str | None = None) -> FAISS:
        """Load a previously‑saved FAISS index from disk."""
        directory = directory or self.persist_directory
        self.vectorstore = FAISS.load_local(
            directory,
            self.embeddings,
            allow_dangerous_deserialization=True,
        )
        logger.info("FAISS index loaded from %s", directory)
        return self.vectorstore

    # ── Retrieval ───────────────────────────────────────────────────────
    def as_retriever(self, top_k: int = RETRIEVAL_TOP_K):
        """Return a LangChain Retriever backed by this FAISS index."""
        if self.vectorstore is None:
            raise ValueError(
                "Vector store is not initialised. Load or create an index first."
            )
        return self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": top_k},
        )

    def similarity_search(
        self, query: str, top_k: int = RETRIEVAL_TOP_K
    ) -> List[Document]:
        """Return the *top_k* most similar chunks for *query*."""
        if self.vectorstore is None:
            raise ValueError("Vector store is not initialised.")
        return self.vectorstore.similarity_search(query, k=top_k)

    # ── Helpers ─────────────────────────────────────────────────────────
    def index_exists(self, directory: str | None = None) -> bool:
        """Check whether a persisted FAISS index exists on disk."""
        directory = directory or self.persist_directory
        return os.path.exists(os.path.join(directory, "index.faiss"))
