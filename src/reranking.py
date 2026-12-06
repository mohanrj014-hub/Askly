from sentence_transformers import CrossEncoder
from langchain_core.documents import Document

from src.config import RERANKER_MODEL


def get_cross_encoder() -> CrossEncoder:
    return CrossEncoder(RERANKER_MODEL)


def rerank_documents(cross_encoder: CrossEncoder, query: str, candidates: list, top_k: int):
    if not candidates:
        return [], None
    pairs = [(query, document.page_content) for document in candidates]
    try:
        scores = cross_encoder.predict(pairs)
        ranked = []
        for document, score in zip(candidates, scores):
            try:
                item = document.model_copy(deep=True)
            except AttributeError:
                item = Document(
                    page_content=document.page_content,
                    metadata=dict(document.metadata or {}),
                )
            item.metadata["reranker_score"] = float(score)
            ranked.append(item)
        ranked.sort(
            key=lambda document: document.metadata.get("reranker_score", float("-inf")),
            reverse=True,
        )
        return ranked[:top_k], None
    except Exception as exc:
        return candidates[:top_k], str(exc)
