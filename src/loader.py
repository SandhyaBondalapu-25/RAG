"""
Document loader — reads PDF, TXT, and Markdown files using LangChain
loaders backed by PyPDF.
"""

import os
from typing import List

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document

from src.utils import (
    logger,
    DATA_RAW_DIR,
    SUPPORTED_EXTENSIONS,
    get_file_extension,
)


class DocumentLoader:
    """Load documents from individual files or an entire directory."""

    def __init__(self, data_dir: str = DATA_RAW_DIR) -> None:
        self.data_dir = data_dir

    # ── single file ─────────────────────────────────────────────────────
    def load_single_document(self, file_path: str) -> List[Document]:
        """Load a single file and return a list of LangChain Documents."""
        ext = get_file_extension(file_path)

        if ext == ".pdf":
            loader = PyPDFLoader(file_path)
        elif ext in (".txt", ".md"):
            loader = TextLoader(file_path, encoding="utf-8")
        else:
            raise ValueError(
                f"Unsupported file format: {ext}. "
                f"Supported formats: {SUPPORTED_EXTENSIONS}"
            )

        documents = loader.load()

        # Enrich metadata
        for doc in documents:
            doc.metadata.setdefault("source", file_path)
            doc.metadata.setdefault("filename", os.path.basename(file_path))

        logger.info(
            "Loaded %d page(s) from %s", len(documents), os.path.basename(file_path)
        )
        return documents

    # ── directory walk ──────────────────────────────────────────────────
    def load_directory(self, directory: str | None = None) -> List[Document]:
        """Recursively load all supported files from *directory*."""
        directory = directory or self.data_dir
        all_documents: List[Document] = []

        for root, _, files in os.walk(directory):
            for fname in sorted(files):
                fpath = os.path.join(root, fname)
                if get_file_extension(fpath) not in SUPPORTED_EXTENSIONS:
                    continue
                try:
                    docs = self.load_single_document(fpath)
                    all_documents.extend(docs)
                except Exception as exc:
                    logger.error("Failed to load %s: %s", fname, exc)

        logger.info(
            "Total documents loaded from directory: %d", len(all_documents)
        )
        return all_documents
