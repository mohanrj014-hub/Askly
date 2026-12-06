from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document

from src.config import PROJECT_ROOT


def relative_source(source: str) -> str:
    path = Path(source)
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except (ValueError, RuntimeError):
        return path.name


def normalize_documents(documents: Iterable[Document]) -> list[Document]:
    normalized = []
    for document in documents:
        metadata = dict(document.metadata or {})
        if "source" in metadata:
            metadata["source"] = relative_source(str(metadata["source"]))
        normalized.append(Document(page_content=document.page_content, metadata=metadata))
    return normalized
