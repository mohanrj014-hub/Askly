# PRD.md — Enterprise-Style Markdown RAG Assistant

## 1. Project Overview

Build a simple, reliable, locally runnable Retrieval-Augmented Generation (RAG) application over seven Markdown source documents. The application must let a user ask questions, inspect the retrieved context, read the generated answer, and revisit earlier conversation threads from a left-hand conversation-history panel.

This is an intentionally straightforward implementation. Prioritize correctness, understandable code, reproducibility, and a clean user experience over infrastructure complexity.

### Important scope decision

The latest UI requirement is **Streamlit**, not React. Implement the user interface in Streamlit. Do not create a React frontend or introduce a separate frontend build pipeline.

## 2. Goals

1. Ingest seven `.md` files from the project's `docs/` directory.
2. Split the documents into fixed-size chunks using LangChain's `RecursiveCharacterTextSplitter`.
3. Generate embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
4. Persist vectors in ChromaDB.
5. Retrieve relevant content using both dense vector retrieval and sparse BM25 retrieval.
6. Expand the user's question into multiple query variations before retrieval.
7. Combine dense and sparse results, remove duplicates, and rerank candidates using a Hugging Face cross-encoder.
8. Use Groq's GPT-OSS 20B model to generate grounded answers.
9. Preserve conversation history and use prior turns to interpret follow-up questions.
10. Display retrieved context and the final answer clearly in Streamlit.

## 3. Explicit Non-Goals

Do not implement the following in this version:

- React, Next.js, or another frontend framework.
- RAGAS or other automated evaluation frameworks.
- Streaming responses or token-by-token output.
- Async functions, `asyncio`, coroutines, or asynchronous API calls.
- Agents, LangGraph, tool calling, MCP, or web search.
- User authentication, multi-user permissions, or enterprise SSO.
- Cloud deployment, Docker, Kubernetes, or distributed infrastructure.
- Complex observability, tracing, dashboards, or logging pipelines.
- External databases for chat history.
- File uploads or ingestion interfaces.
- PDF, DOCX, web-page, or other non-Markdown ingestion.
- Semantic caching.

Keep the implementation synchronous and easy to understand.

## 4. Existing Environment and Assumptions

The user will create the working directory and prepare the Python virtual environment before implementation begins.

- The Python virtual environment already exists and will be activated before running the application.
- A `.env` file already exists in the project root and contains the Groq API key.
- Seven Markdown source files will be placed in `docs/`.
- The implementation must not create or activate a virtual environment.
- Do not overwrite the user's existing `.env` file.
- Do not ask the user to paste API keys into source code.
- Do not expose the Groq API key in the Streamlit UI or browser.
- Read configuration from environment variables using `python-dotenv`.

Expected environment variable:

```dotenv
GROQ_API_KEY=your_existing_groq_api_key
```

Use the Groq model identifier `openai/gpt-oss-20b` unless the installed Groq SDK/provider integration requires a currently supported equivalent. Keep the model name in a single configuration constant so it can be changed easily.

## 5. Recommended Project Structure

Create a simple, modular Python project. Do not use classes unless a library requires them. Prefer small, clearly named functions.

```text
project/
├── .env                         # Already exists; never overwrite
├── .gitignore
├── requirements.txt
├── README.md
├── PRD.md
├── docs/
│   ├── source_1.md
│   ├── source_2.md
│   ├── source_3.md
│   ├── source_4.md
│   ├── source_5.md
│   ├── source_6.md
│   └── source_7.md
├── data/
│   └── chroma_db/               # Persistent ChromaDB directory
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── ingestion.py
│   ├── retrieval.py
│   ├── reranking.py
│   ├── llm.py
│   ├── conversation.py
│   └── utils.py
└── app.py                       # Streamlit entry point
```

The seven source filenames are illustrative. The implementation must discover all `.md` files directly inside `docs/` rather than hardcoding filenames.

## 6. Technology Stack

| Layer | Technology |
|---|---|
| Language | Python |
| UI | Streamlit |
| RAG orchestration | LangChain |
| LLM provider | Groq |
| Chat model | GPT-OSS 20B (`openai/gpt-oss-20b`) |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector database | ChromaDB |
| Sparse retrieval | LangChain BM25 retriever |
| Chunking | LangChain `RecursiveCharacterTextSplitter` |
| Reranking | Hugging Face cross-encoder via `sentence-transformers` |
| Configuration | `python-dotenv` |
| Execution model | Synchronous only |

Use compatible, current package versions and the appropriate LangChain integration packages. Do not assume that every integration is included in the base `langchain` package. Add the necessary packages to `requirements.txt`.

Prefer current LangChain interfaces and avoid deprecated imports. Keep imports aligned with the installed package versions.

## 7. Document Ingestion

### 7.1 Source discovery

- Read Markdown files from the `docs/` directory.
- Process all files with a `.md` extension.
- Fail with a clear, actionable error if the directory does not exist or contains no Markdown files.
- Load files using LangChain's `DirectoryLoader`/`TextLoader`, or an equally simple LangChain-native Markdown loading approach.
- Preserve source filename/path metadata on every loaded document.
- Ensure text is decoded safely as UTF-8.

### 7.2 Chunking

Use `RecursiveCharacterTextSplitter` with these exact settings:

```python
chunk_size = 512
chunk_overlap = 16
```

Use a sensible separator hierarchy suitable for Markdown, while retaining the specified chunk size and overlap. Do not add a second chunking mechanism.

Each chunk must retain useful metadata, at minimum:

- `source`: source filename or relative path.
- `chunk_index`: sequential chunk number within its source document.

If useful and straightforward, preserve additional metadata such as document title. Do not rely on metadata values that ChromaDB cannot store; convert metadata to supported primitive values.

### 7.3 Embeddings and ChromaDB

- Use `sentence-transformers/all-MiniLM-L6-v2` through a LangChain-compatible Hugging Face embeddings integration.
- Use ChromaDB through LangChain's `Chroma` vector-store integration.
- Persist the vector store under `data/chroma_db/`.
- Use a stable collection name, such as `markdown_rag_collection`.
- Configure the embedding model consistently for both ingestion and querying.
- Do not regenerate embeddings on every Streamlit rerun.

### 7.4 Safe ingestion and re-ingestion

Implement a simple ingestion routine that can be run independently from the UI or through a clearly documented command.

Requirements:

1. On first run, load, split, embed, and persist all seven Markdown files.
2. On later application starts, reuse the persisted ChromaDB collection rather than blindly adding duplicate chunks.
3. Provide a deliberate rebuild/re-ingestion path that clears and recreates the collection from the current contents of `docs/`.
4. Make the rebuild operation explicit. Never silently delete the persisted collection.
5. Store enough source metadata to identify which source file produced each chunk.

A simple full rebuild is acceptable. Incremental indexing, file hashing, background jobs, and complex synchronization are not required.

## 8. Query Processing and Retrieval Pipeline

Implement the following stages in this order.

### 8.1 Conversation-aware query contextualization

Before query expansion and retrieval, interpret the latest user message using the current conversation history.

Example:

- Earlier user question: "What is the annual leave entitlement?"
- Follow-up: "What about sick leave?"

The system should understand that the follow-up is another question about the same source-document domain, without incorrectly replacing the new question with the previous one.

Use the Groq chat model to produce a standalone, context-aware version of the latest question when conversation history is relevant. If no prior conversation exists, use the original question unchanged.

Do not add unnecessary contextualization for a clearly self-contained question. Keep the original user question available for answer generation and display.

### 8.2 Query expansion

Use the Groq chat model to generate **three alternative search queries** for the contextualized question.

Requirements:

- Preserve the original question.
- Generate three meaningfully different search formulations.
- Do not answer the question during expansion.
- Do not introduce unsupported facts, assumptions, or entities.
- Return clean structured output, preferably a simple list of strings.
- Validate the model output and fall back to the original query if parsing fails.

The original/contextualized query and its three alternatives should be used for retrieval. Avoid generating excessive variations.

### 8.3 Dense retrieval

- Use the persisted ChromaDB vector store.
- Retrieve semantically similar chunks for each expanded query.
- Use a configurable top-k value, initially `k=5` per query.
- Keep source metadata and any available similarity information with each result.

### 8.4 Sparse retrieval

- Build a LangChain `BM25Retriever` over the ingested chunks.
- Use the same original/contextualized and expanded queries.
- Configure a reasonable initial `k=5` per query.
- BM25 is an in-memory retriever rebuilt from the source chunks at application startup. ChromaDB remains the persistent vector store.
- Do not introduce Elasticsearch, OpenSearch, or another external search service.

### 8.5 Hybrid result fusion

Combine the dense and BM25 results from all query variations.

Use **Reciprocal Rank Fusion (RRF)** or an equivalently simple rank-based fusion method. RRF is preferred because dense similarity scores and BM25 scores are not directly comparable.

Requirements:

- Combine results across both retrievers and all query variations.
- Deduplicate chunks using a stable identity, such as source plus chunk index, with a safe text-based fallback.
- Preserve document text and metadata.
- Rank fused candidates by their fused rank score.
- Keep the fusion implementation simple and independently testable.

Retrieve enough candidates for reranking. A reasonable initial setting is up to 20 unique fused candidates, subject to the number of available chunks.

### 8.6 Cross-encoder reranking

Use a Hugging Face cross-encoder through the `sentence-transformers` library.

Recommended initial model:

```text
cross-encoder/ms-marco-MiniLM-L-6-v2
```

Requirements:

- Score each candidate using the contextualized user query and candidate chunk.
- Sort candidates by cross-encoder score in descending order.
- Return the top 5 chunks as final context.
- Load the cross-encoder once and reuse it during the application session.
- Keep the model name configurable.
- Do not require a GPU; CPU execution must work.

### 8.7 Final context

Prepare a clearly delimited context block from the top 5 reranked chunks.

For every context chunk, retain:

- Source filename.
- Chunk index.
- Chunk text.
- Reranker score, if available.

Do not silently remove source information. The UI must be able to display the retrieved context and its source.

## 9. Answer Generation

Use LangChain's Groq chat model integration to call Groq GPT-OSS 20B.

Use a normal synchronous invocation (for example, LangChain's `.invoke()` method). Do not use streaming or asynchronous methods.

### 9.1 Prompt requirements

The answer-generation prompt must instruct the LLM to:

1. Answer using the supplied retrieved context.
2. Avoid inventing facts not supported by the context.
3. Clearly say when the provided documents do not contain enough information.
4. Distinguish between information explicitly stated in the documents and reasonable interpretation.
5. Provide a clear, useful answer rather than dumping retrieved passages.
6. Cite the source filename for relevant claims, using the source metadata supplied with each chunk.
7. Avoid claiming that a source says something when the retrieved context does not support it.

Pass relevant conversation history so follow-up questions are answered coherently. Keep the retrieved context as the factual grounding source.

### 9.2 Answer output

Return a normal, non-streaming response. The application should display:

- Final answer.
- Source references/citations.
- Retrieved context in a separate expandable or clearly separated section.

Do not require a strict JSON answer format unless it materially simplifies reliable rendering. A clear Markdown answer with source references is sufficient.

## 10. Basic Conversational Memory

Implement basic, in-session conversational memory using Streamlit session state.

Requirements:

- Maintain separate conversation threads.
- Store each thread's messages in order.
- Each message should record its role (`user` or `assistant`) and content.
- Store the retrieved context and source metadata for assistant responses when practical, so a previous answer can be inspected.
- When a user sends a follow-up question in a thread, pass a bounded window of prior user/assistant messages to the contextualization and answer-generation stages.
- Do not pass the entire conversation indefinitely. Use a configurable recent-message window, initially the last 10 messages.
- Keep conversation history isolated between threads.
- Provide a way to start a new conversation.
- Selecting a previous thread in the sidebar should display that thread's messages in chronological order.
- Session persistence across browser refreshes or server restarts is not required in this version.

Do not introduce Redis, SQL databases, LangGraph checkpointing, or a separate memory service.

## 11. Streamlit User Interface

Keep the UI simple, clean, and usable. Do not build an elaborate enterprise dashboard.

### 11.1 Layout

Use a two-part layout:

**Left sidebar — Conversation history**

- Application title or compact branding.
- A `New Chat` button.
- List of existing conversation threads.
- A readable thread title, generated from the first user question or a short safe truncation of it.
- Selecting a thread loads its conversation.
- The active thread should be visually distinguishable.

**Main panel — Chat**

- Display the active conversation in chronological order using Streamlit's chat UI components.
- Provide a chat input at the bottom.
- Display user questions and assistant answers clearly.
- Show the final answer in the assistant message.
- Under each assistant answer, provide an expandable `Retrieved Context` section.
- Within retrieved context, display each chunk separately with its source filename and chunk index.
- Make source information easy to identify.
- Show a simple spinner or progress indicator while the synchronous request is running.

### 11.2 User experience

- A user enters a question and submits it.
- The application displays the user question immediately.
- The backend executes the full RAG pipeline synchronously.
- Once complete, display the final answer and retrieved context.
- The user can ask a follow-up in the same thread.
- The user can switch to another thread or create a new one.

### 11.3 UI exclusions

Do not add:

- Streaming token effects.
- Complex dashboards or analytics.
- Authentication screens.
- File-upload controls.
- Evaluation charts.
- Configuration-heavy settings panels.
- Excessive visual decoration.

## 12. Application Startup and Resource Management

Streamlit reruns the script after user interactions. Avoid reloading expensive resources on every rerun.

Use `st.cache_resource` or an equivalent simple Streamlit-supported approach to cache:

- Embedding model.
- ChromaDB vector-store connection.
- Groq chat model client.
- Cross-encoder model.
- BM25 retriever or its underlying indexed documents, where appropriate.

Use `st.session_state` for:

- Conversation threads.
- Active conversation ID.
- Per-thread messages.
- Other lightweight UI state.

Ensure that the ChromaDB collection is initialized before retrieval. If the collection has not been ingested, show a clear message explaining how to run ingestion.

Do not perform unnecessary document ingestion on every Streamlit rerun.

## 13. Configuration

Centralize configuration in `src/config.py`.

At minimum, define:

```python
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
```

Also define project-relative paths for `docs/` and `data/chroma_db/`. Do not rely on the current working directory being a particular shell location; resolve paths relative to the project root.

Load `.env` with `python-dotenv` and validate that `GROQ_API_KEY` is present before making a Groq request. Provide a helpful error if it is missing.

## 14. Error Handling

Implement simple, user-friendly error handling for:

- Missing or invalid Groq API key.
- Groq API errors, rate limits, and timeouts.
- Missing `docs/` directory or no Markdown files.
- Empty or whitespace-only user questions.
- ChromaDB initialization or persistence errors.
- Embedding-model download/loading errors.
- Cross-encoder loading or scoring errors.
- Empty retrieval results.
- Invalid query-expansion output.

Do not expose API keys, stack traces, or sensitive configuration in the UI. During development, errors may be printed in the terminal, but do not build a logging or observability framework.

If reranking fails, a simple fallback to the fused retrieval ranking is acceptable, with a clear internal indication of the fallback. If no useful context is retrieved, the LLM should be instructed to say that the documents do not provide sufficient information rather than fabricate an answer.

## 15. Security and Repository Hygiene

- Keep `.env` out of version control.
- Add `.env`, Python virtual-environment directories, `__pycache__/`, and other generated files to `.gitignore`.
- Never place the Groq API key in frontend-visible code or output.
- Do not commit ChromaDB data unless explicitly requested.
- Keep source documents in `docs/`.
- Do not log secrets or full environment contents.

## 16. Requirements File

Create `requirements.txt` with the compatible packages needed for the implementation. Include the relevant packages for:

- Streamlit.
- LangChain core and required integration packages.
- Groq chat model integration.
- ChromaDB and its LangChain integration.
- Hugging Face/Sentence Transformers embeddings.
- BM25 retrieval dependencies.
- Cross-encoder reranking.
- Python dotenv.
- Markdown document loading.

Avoid unnecessary dependencies. Pin compatible versions where practical, but do not invent version constraints that make the packages incompatible. Ensure the imports used in the source code match the packages listed.

## 17. Suggested Implementation Sequence

GitHub Copilot should implement the project in small, verifiable stages rather than generating the entire application as one tangled script.

1. Inspect the existing project directory and preserve the existing `.env` and virtual environment.
2. Create the project structure and `.gitignore`.
3. Create `requirements.txt` and `src/config.py`.
4. Implement Markdown loading and chunking in `src/ingestion.py`.
5. Implement ChromaDB creation, persistence, loading, and explicit rebuild behavior.
6. Implement dense retrieval, BM25 retrieval, query expansion, and RRF fusion in `src/retrieval.py`.
7. Implement cross-encoder reranking in `src/reranking.py`.
8. Implement Groq model initialization and grounded answer generation in `src/llm.py`.
9. Implement conversation-context handling in `src/conversation.py`.
10. Implement the Streamlit interface in `app.py`.
11. Add clear setup and run instructions to `README.md`.
12. Run basic end-to-end checks and fix import, API, persistence, and UI issues.

Keep functions small and use clear function signatures. Avoid unnecessary abstractions and classes.

## 18. Functional Acceptance Criteria

The application is considered complete when all of the following work:

### Ingestion

- [ ] The application discovers all seven Markdown files in `docs/`.
- [ ] Each document is split using chunk size 512 and overlap 16.
- [ ] Each chunk retains source and chunk-index metadata.
- [ ] Embeddings are generated using `all-MiniLM-L6-v2`.
- [ ] ChromaDB persists vectors under `data/chroma_db/`.
- [ ] Restarting the application reuses the persisted collection without duplicating chunks.
- [ ] An explicit rebuild can recreate the collection from the current source files.

### Retrieval and generation

- [ ] A user query is contextualized when conversation history is relevant.
- [ ] Three alternative queries are generated, in addition to the main query.
- [ ] Dense ChromaDB retrieval is performed.
- [ ] BM25 sparse retrieval is performed.
- [ ] Results from both retrieval methods and query variations are fused and deduplicated.
- [ ] A Hugging Face cross-encoder reranks the candidate chunks.
- [ ] The top five reranked chunks are supplied as context.
- [ ] Groq GPT-OSS 20B generates a grounded answer.
- [ ] Answers identify supporting source filenames.
- [ ] The application does not fabricate an answer when the context is insufficient.

### Conversation and UI

- [ ] The Streamlit UI has a left-hand conversation-history sidebar.
- [ ] A user can create a new conversation.
- [ ] A user can switch between existing conversation threads.
- [ ] Messages appear in chronological order.
- [ ] Follow-up questions use relevant earlier conversation turns.
- [ ] The final answer is displayed clearly.
- [ ] Retrieved context is visible separately for each assistant response.
- [ ] Each displayed chunk identifies its source and chunk index.
- [ ] Responses are synchronous and non-streaming.

### Simplicity and execution

- [ ] No React frontend is created.
- [ ] No async functions, coroutines, or streaming are used.
- [ ] No RAGAS evaluation is implemented.
- [ ] No logging/observability platform is introduced.
- [ ] The application runs using the already-created and activated virtual environment.
- [ ] The Groq API key is read from the existing `.env` file and is never exposed.

## 19. Run Instructions

Document the following commands in `README.md`. The user activates the existing virtual environment separately before running them.

Install dependencies:

```bash
pip install -r requirements.txt
```

Run ingestion (document the exact implemented command, for example):

```bash
python -m src.ingestion
```

Launch the application:

```bash
streamlit run app.py
```

The ingestion command should be safe to run according to the documented behavior. Rebuilding the collection must require an explicit rebuild option or clearly named command.

## 20. Instructions to GitHub Copilot

Treat this PRD as the source of truth.

- Implement the complete working application, not just illustrative snippets or pseudocode.
- Follow the project structure and technology choices in this document.
- The latest UI requirement is Streamlit. Do not implement React.
- Use LangChain for document loading, splitting, embeddings/vector-store integration, retrievers, and chat-model orchestration wherever supported by stable integrations.
- Use Groq GPT-OSS 20B and the existing `.env` API key.
- Use synchronous calls only.
- Do not add features listed under Non-Goals.
- Do not silently change the chunking parameters, embedding model, LLM, vector database, or reranker.
- Verify package imports and APIs against the installed versions.
- Ensure all paths are project-relative and the application works when launched from the project root.
- Do not overwrite existing user files or environment configuration.
- If a requirement cannot be implemented exactly because of a library/API compatibility issue, explain the issue and use the simplest compatible alternative without changing the intended behavior.
- After implementation, provide a concise summary of created files, installation steps, ingestion steps, launch command, and any remaining manual action.

**Definition of done:** A user can launch the Streamlit application, select or create a chat thread, ask a question about the seven Markdown documents, see a grounded answer and its retrieved source chunks, and ask a context-dependent follow-up question in the same thread.
