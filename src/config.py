import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "docs"
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma_db"

GROQ_MODEL = "openai/gpt-oss-20b"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

CHUNK_SIZE = 512
CHUNK_OVERLAP = 16

DENSE_TOP_K = 5
BM25_TOP_K = 5
FINAL_CONTEXT_TOP_K = 5
MAX_FUSED_CANDIDATES = 20
MAX_HISTORY_MESSAGES = 10
COLLECTION_NAME = "markdown_rag_collection"

load_dotenv(PROJECT_ROOT / ".env")


def get_groq_api_key() -> str:
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add it to the existing .env file in "
            f"{PROJECT_ROOT}."
        )
    return key
