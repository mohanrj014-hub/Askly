from langchain_groq import ChatGroq

from src.conversation import recent_history
from src.retrieval import format_history, get_chat_model


def format_context(context_chunks: list) -> str:
    if not context_chunks:
        return "NO RETRIEVED DOCUMENT CONTEXT."

    blocks = []
    for document in context_chunks:
        if isinstance(document, tuple):
            continue
        metadata = document.metadata or {}
        source = metadata.get("source", "unknown")
        chunk_index = metadata.get("chunk_index", "unknown")
        score = metadata.get("reranker_score")
        score_text = f", reranker_score={score:.4f}" if isinstance(score, float) else ""
        blocks.append(
            f"[SOURCE: {source} | CHUNK: {chunk_index}{score_text}]\n"
            f"{document.page_content.strip()}"
        )
    return "\n\n".join(blocks)


def generate_answer(
    chat_model: ChatGroq,
    question: str,
    context_chunks: list,
    history: list[dict],
) -> str:
    bounded_history = recent_history(history)
    prompt = (
        "You are a grounded Markdown document assistant. Answer the latest question "
        "using only the supplied retrieved context. Avoid inventing facts. If the "
        "documents do not contain enough information, say so clearly. Distinguish "
        "explicit statements from reasonable interpretation. Give a clear useful "
        "answer, cite relevant claims with source filenames, and do not claim a "
        "source supports information it does not contain.\n\n"
        "Recent conversation:\n"
        f"{format_history(bounded_history) if bounded_history else 'None'}\n\n"
        "Retrieved context:\n"
        f"{format_context(context_chunks)}\n\n"
        f"Latest question:\n{question}"
    )
    response = chat_model.invoke(prompt)
    return str(response.content).strip()
