"""
Utility helpers and centralised configuration.

All tuneable values are read from environment variables (or .env) so the
system can be reconfigured without touching code.
"""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

# ── Load .env if present ────────────────────────────────────────────────────
load_dotenv()

# ── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-22s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger("rag-doc-qa")

# ── Project paths ───────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_RAW_DIR: str = os.getenv("DATA_RAW_DIR", str(BASE_DIR / "data" / "raw"))
DATA_PROCESSED_DIR: str = os.getenv(
    "DATA_PROCESSED_DIR", str(BASE_DIR / "data" / "processed")
)
VECTOR_STORE_DIR: str = os.getenv(
    "VECTOR_STORE_DIR", str(BASE_DIR / "vector_store" / "faiss_index")
)

# ── Embedding model ─────────────────────────────────────────────────────────
EMBEDDING_MODEL_NAME: str = os.getenv(
    "EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2"
)

# ── LLM ─────────────────────────────────────────────────────────────────────
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "huggingface")  # "google" or "huggingface"
GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
LLM_MODEL_NAME: str = os.getenv("LLM_MODEL_NAME", "google/flan-t5-base")
LLM_MAX_LENGTH: int = int(os.getenv("LLM_MAX_LENGTH", "512"))
LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.3"))

# ── Chunking ────────────────────────────────────────────────────────────────
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))

# ── Retrieval ───────────────────────────────────────────────────────────────
RETRIEVAL_TOP_K: int = int(os.getenv("RETRIEVAL_TOP_K", "4"))

# ── Supported file types ───────────────────────────────────────────────────
SUPPORTED_EXTENSIONS: set[str] = {".pdf", ".txt", ".md"}


# ── Helpers ─────────────────────────────────────────────────────────────────
def get_file_extension(file_path: str) -> str:
    """Return the lower-cased file extension (e.g. '.pdf')."""
    return Path(file_path).suffix.lower()


def ensure_directories() -> None:
    """Create project directories if they do not exist yet."""
    for dir_path in [DATA_RAW_DIR, DATA_PROCESSED_DIR, VECTOR_STORE_DIR]:
        os.makedirs(dir_path, exist_ok=True)
        logger.debug("Ensured directory exists: %s", dir_path)
