import uuid

import streamlit as st

from src.config import (
    COLLECTION_NAME,
    FINAL_CONTEXT_TOP_K,
    GROQ_MODEL,
)
from src.conversation import new_thread_title, recent_history
from src.ingestion import collection_count, ensure_ingested, get_embeddings
from src.llm import generate_answer
from src.retrieval import (
    contextualize_question,
    expand_query,
    get_chat_model,
    hybrid_retrieve,
    build_bm25,
)
from src.reranking import get_cross_encoder, rerank_documents


st.set_page_config(page_title="Askly", page_icon="A", layout="wide")


@st.cache_resource(show_spinner=False)
def load_embeddings():
    return get_embeddings()


@st.cache_resource(show_spinner=False)
def load_vector_store():
    embeddings = load_embeddings()
    vector_store, chunks = ensure_ingested(rebuild=False, embeddings=embeddings)
    return vector_store, chunks


@st.cache_resource(show_spinner=False)
def load_chat_model():
    from src.config import get_groq_api_key

    return get_chat_model(get_groq_api_key())


@st.cache_resource(show_spinner=False)
def load_cross_encoder():
    return get_cross_encoder()


@st.cache_resource(show_spinner=False)
def load_bm25(chunks):
    return build_bm25(chunks)


def initialize_state():
    if "threads" not in st.session_state:
        st.session_state.threads = {}
    if "active_thread" not in st.session_state:
        st.session_state.active_thread = None


def create_thread():
    thread_id = str(uuid.uuid4())
    st.session_state.threads[thread_id] = {
        "title": "New conversation",
        "messages": [],
    }
    st.session_state.active_thread = thread_id


initialize_state()

with st.sidebar:
    st.title("Askly")
    if st.button("+ New Chat", use_container_width=True):
        create_thread()

    st.divider()
    for thread_id, thread in reversed(list(st.session_state.threads.items())):
        label = thread["title"]
        if st.button(
            label,
            key=f"thread_{thread_id}",
            use_container_width=True,
            type="primary" if thread_id == st.session_state.active_thread else "secondary",
        ):
            st.session_state.active_thread = thread_id
            st.rerun()

main = st.container()

if st.session_state.active_thread is None:
    create_thread()

active_thread = st.session_state.threads[st.session_state.active_thread]

with main:
    st.subheader(active_thread["title"])

    for message in active_thread["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("context"):
                with st.expander("Retrieved Context"):
                    for document in message["context"]:
                        metadata = document.metadata or {}
                        source = metadata.get("source", "unknown")
                        chunk_index = metadata.get("chunk_index", "unknown")
                        score = metadata.get("reranker_score")
                        heading = f"{source} - chunk {chunk_index}"
                        if isinstance(score, float):
                            heading += f" (reranker: {score:.4f})"
                        st.markdown(f"**{heading}**")
                        st.write(document.page_content)

    question = st.chat_input("Ask a question about the documents")
    if question:
        question = question.strip()
        if not question:
            st.warning("Please enter a non-empty question.")
        else:
            if active_thread["title"] == "New conversation":
                active_thread["title"] = new_thread_title(question)

            active_thread["messages"].append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            with st.spinner("Searching the documents and generating an answer..."):
                try:
                    history = recent_history(active_thread["messages"][:-1])
                    chat_model = load_chat_model()
                    contextualized = contextualize_question(chat_model, question, history)
                    alternatives = expand_query(chat_model, contextualized)

                    vector_store, chunks = load_vector_store()
                    if collection_count(vector_store) == 0:
                        raise RuntimeError(
                            "The document collection is empty. Run "
                            "`python -m src.ingestion` in the project directory."
                        )

                    bm25 = load_bm25(tuple(chunks))
                    candidates = hybrid_retrieve(
                        vector_store,
                        bm25,
                        question,
                        contextualized,
                        alternatives,
                    )
                    if not candidates:
                        context_chunks = []
                        rerank_error = None
                    else:
                        reranker = load_cross_encoder()
                        context_chunks, rerank_error = rerank_documents(
                            reranker,
                            contextualized,
                            candidates,
                            FINAL_CONTEXT_TOP_K,
                        )

                    answer = generate_answer(
                        chat_model,
                        question,
                        context_chunks,
                        history,
                    )
                except Exception as exc:
                    answer = f"I could not complete the request: {exc}"
                    context_chunks = []

            with st.chat_message("assistant"):
                st.markdown(answer)
                if context_chunks:
                    with st.expander("Retrieved Context"):
                        for document in context_chunks:
                            metadata = document.metadata or {}
                            source = metadata.get("source", "unknown")
                            chunk_index = metadata.get("chunk_index", "unknown")
                            score = metadata.get("reranker_score")
                            heading = f"{source} - chunk {chunk_index}"
                            if isinstance(score, float):
                                heading += f" (reranker: {score:.4f})"
                            st.markdown(f"**{heading}**")
                            st.write(document.page_content)

            active_thread["messages"].append(
                {
                    "role": "assistant",
                    "content": answer,
                    "context": context_chunks,
                }
            )
