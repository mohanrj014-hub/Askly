import argparse
import shutil
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import (
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    DOCS_DIR,
    EMBEDDING_MODEL,
)
from src.utils import normalize_documents, relative_source


def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def discover_documents():
    if not DOCS_DIR.exists():
        raise FileNotFoundError(
            f"Documents directory does not exist: {DOCS_DIR}. "
            "Create it and add Markdown .md source files."
        )

    markdown_files = sorted(DOCS_DIR.glob("*.md"))
    if not markdown_files:
        raise FileNotFoundError(
            f"No Markdown (.md) files found in {DOCS_DIR}. "
            "Add source documents before running ingestion."
        )
    return markdown_files


def load_and_split_documents():
    discover_documents()
    loader = DirectoryLoader(
        str(DOCS_DIR),
        glob="*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        use_multithreading=False,
        show_progress=False,
        silent_errors=False,
    )
    documents = normalize_documents(loader.load())

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n## ", "\n# ", "\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    chunk_counts = {}
    for chunk in chunks:
        source = str(chunk.metadata.get("source", "unknown"))
        chunk_index = chunk_counts.get(source, 0)
        chunk.metadata["source"] = relative_source(source)
        chunk.metadata["chunk_index"] = chunk_index
        chunk.metadata["document_title"] = Path(source).stem
        chunk_counts[source] = chunk_index + 1

    return chunks


def get_vector_store(embeddings=None) -> Chroma:
    if embeddings is None:
        embeddings = get_embeddings()
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )


def collection_count(vector_store: Chroma) -> int:
    try:
        return vector_store._collection.count()
    except Exception:
        return 0


def ensure_ingested(rebuild: bool = False, embeddings=None) -> tuple[Chroma, list]:
    chunks = load_and_split_documents()
    if rebuild:
        if CHROMA_DIR.exists():
            shutil.rmtree(CHROMA_DIR)
    vector_store = get_vector_store(embeddings)
    if rebuild or collection_count(vector_store) == 0:
        vector_store.add_documents(chunks)
    return vector_store, chunks


def rebuild_collection() -> int:
    embeddings = get_embeddings()
    vector_store, chunks = ensure_ingested(rebuild=True, embeddings=embeddings)
    return len(chunks)


def main():
    parser = argparse.ArgumentParser(description="Ingest Markdown documents into ChromaDB.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Explicitly delete and recreate the persisted collection.",
    )
    args = parser.parse_args()
    try:
        chunk_count = (
            rebuild_collection()
            if args.rebuild
            else len(ensure_ingested()[1])
        )
        action = "rebuilt" if args.rebuild else "ingestion checked"
        print(f"Successfully {action}: {chunk_count} chunks.")
        print(f"Vector store: {CHROMA_DIR}")
    except Exception as exc:
        raise SystemExit(f"Ingestion failed: {exc}") from exc


if __name__ == "__main__":
    main()
