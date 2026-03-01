"""
Text splitter — breaks documents into smaller, overlapping chunks
suitable for embedding and retrieval.
"""

from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from src.utils import logger, CHUNK_SIZE, CHUNK_OVERLAP


class TextSplitter:
    """Wraps LangChain's RecursiveCharacterTextSplitter with project defaults."""

    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Split a list of Documents into smaller chunks."""
        chunks = self.splitter.split_documents(documents)
        logger.info(
            "Split %d document(s) into %d chunk(s)  "
            "(chunk_size=%d, overlap=%d)",
            len(documents),
            len(chunks),
            self.chunk_size,
            self.chunk_overlap,
        )
        return chunks
