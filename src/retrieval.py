import json
import re

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_groq import ChatGroq

from src.config import (
    BM25_TOP_K,
    DENSE_TOP_K,
    GROQ_MODEL,
    MAX_FUSED_CANDIDATES,
)


def get_chat_model(api_key: str) -> ChatGroq:
    return ChatGroq(
        api_key=api_key,
        model=GROQ_MODEL,
        temperature=0,
    )


def contextualize_question(
    chat_model: ChatGroq,
    question: str,
    history: list[dict],
) -> str:
    if not history:
        return question

    prompt = (
        "Create a standalone search question from the latest user question and the "
        "recent conversation. Preserve the latest question's meaning and do not "
        "answer it. If it is already fully self-contained, return it unchanged. "
        "Return only the standalone question.\n\n"
        f"Recent conversation:\n{format_history(history)}\n\n"
        f"Latest user question:\n{question}"
    )
    result = chat_model.invoke(prompt)
    standalone = str(result.content).strip()
    return standalone or question


def format_history(history: list[dict]) -> str:
    lines = []
    for message in history:
        role = "User" if message["role"] == "user" else "Assistant"
        lines.append(f"{role}: {message['content']}")
    return "\n".join(lines)


def expand_query(chat_model: ChatGroq, contextualized_question: str) -> list[str]:
    prompt = (
        "Generate exactly three meaningfully different search formulations of the "
        "following question. Preserve the original topic and do not answer the "
        "question or introduce unsupported facts. Return valid JSON as an object "
        'with a \"queries\" array containing only the three strings.\n\n'
        f"Question: {contextualized_question}"
    )
    try:
        result = chat_model.invoke(prompt)
        content = str(result.content).strip()
        match = re.search(r"\{.*\}", content, flags=re.DOTALL)
        parsed = json.loads(match.group(0) if match else content)
        queries = parsed.get("queries", []) if isinstance(parsed, dict) else []
        clean = []
        for query in queries:
            if isinstance(query, str):
                value = query.strip()
                if value and value not in clean:
                    clean.append(value)
        if len(clean) == 3:
            return clean
    except (json.JSONDecodeError, AttributeError, TypeError):
        pass
    return [contextualized_question]


def document_key(document: Document) -> str:
    metadata = document.metadata or {}
    source = str(metadata.get("source", ""))
    chunk_index = metadata.get("chunk_index")
    if source and chunk_index is not None:
        return f"{source}::{chunk_index}"
    return "text::" + document.page_content.strip()


def reciprocal_rank_fusion(result_sets: list[list[Document]]) -> list[Document]:
    scores = {}
    documents = {}
    for ranked_documents in result_sets:
        for rank, document in enumerate(ranked_documents, start=1):
            key = document_key(document)
            scores[key] = scores.get(key, 0.0) + 1.0 / (60 + rank)
            documents.setdefault(key, document)
    return [
        documents[key]
        for key in sorted(scores, key=lambda item: (-scores[item], item))
    ]


def build_bm25(documents: list[Document]) -> BM25Retriever:
    return BM25Retriever.from_documents(documents, k=BM25_TOP_K)


def hybrid_retrieve(
    vector_store,
    bm25_retriever: BM25Retriever,
    original_question: str,
    contextualized_question: str,
    alternative_queries: list[str],
) -> list[Document]:
    queries = [contextualized_question]
    queries.extend(query for query in alternative_queries if query != contextualized_question)
    if original_question not in queries:
        queries.insert(0, original_question)

    ranked_lists = []
    for query in queries:
        dense = vector_store.similarity_search(query, k=DENSE_TOP_K)
        ranked_lists.append(dense)
        bm25_retriever.k = BM25_TOP_K
        sparse = bm25_retriever.invoke(query)
        ranked_lists.append(sparse)

    fused = reciprocal_rank_fusion(ranked_lists)
    return fused[:MAX_FUSED_CANDIDATES]
