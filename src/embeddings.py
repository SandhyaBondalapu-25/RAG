"""
Embedding module — creates vector representations of text using a
lightweight HuggingFace sentence-transformer model.

Default model: all-MiniLM-L6-v2  (~80 MB, very fast on CPU)
Configurable via EMBEDDING_MODEL_NAME env var.
"""

from __future__ import annotations

from langchain_huggingface import HuggingFaceEmbeddings

from src.utils import (
    logger,
    EMBEDDING_MODEL_NAME,
)


class EmbeddingModel:
    """Thin wrapper that builds and exposes a LangChain‑compatible
    HuggingFace Embedding object."""

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        logger.info("Loading embedding model: %s …", model_name)

        model_kwargs: dict = {}
        if device:
            model_kwargs["device"] = device

        self.embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs=model_kwargs,
        )
        logger.info("Embedding model loaded successfully")

    def get_embeddings(self) -> HuggingFaceEmbeddings:
        """Return the underlying LangChain embedding object."""
        return self.embeddings
