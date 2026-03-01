"""
Standalone ingestion script.

Run this to process every document in data/raw/ and build
(or rebuild) the FAISS vector index:

    python ingest.py
"""

import sys

from src.loader import DocumentLoader
from src.splitter import TextSplitter
from src.embeddings import EmbeddingModel
from src.vectordb import VectorDatabase
from src.utils import logger, ensure_directories


def main() -> None:
    ensure_directories()

    # 1 ── Load documents
    loader = DocumentLoader()
    documents = loader.load_directory()
    if not documents:
        logger.error(
            "No documents found in data/raw/.  "
            "Add PDF / TXT / MD files and try again."
        )
        sys.exit(1)

    # 2 ── Split into chunks
    splitter = TextSplitter()
    chunks = splitter.split_documents(documents)

    # 3 ── Embed & persist
    embedding_model = EmbeddingModel()
    vector_db = VectorDatabase(embedding_model=embedding_model)
    vector_db.create_from_documents(chunks)
    vector_db.save()

    # 4 ── Summary
    logger.info("═" * 50)
    logger.info("  Ingestion complete!")
    logger.info("  Documents loaded : %d", len(documents))
    logger.info("  Chunks created   : %d", len(chunks))
    logger.info("═" * 50)


if __name__ == "__main__":
    main()
