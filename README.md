# Askly

Askly is a local Streamlit RAG assistant over the Markdown files in `docs/`.

## Setup

Activate the virtual environment you created separately, then install dependencies:

```bash
pip install -r requirements.txt
```

The existing `.env` file must contain:

```dotenv
GROQ_API_KEY=your_key_here
```

## Ingest documents

Safe incremental startup check:

```bash
python -m src.ingestion
```

If the persistent collection is missing or empty, ingestion adds the chunks. To explicitly delete the collection and rebuild it from the current Markdown files:

```bash
python -m src.ingestion --rebuild
```

The rebuild option is deliberately separate from normal ingestion.

## Run the application

```bash
streamlit run app.py
```

Open the local URL shown by Streamlit. Use **New Chat** to create a thread, or select an existing thread in the sidebar.

## Project layout

- `app.py`: Streamlit chat interface
- `src/config.py`: model names and project-relative paths
- `src/ingestion.py`: Markdown loading, chunking, and ChromaDB persistence
- `src/retrieval.py`: contextualization, query expansion, dense/BM25 retrieval, and RRF
- `src/reranking.py`: cross-encoder reranking
- `src/llm.py`: grounded Groq answer generation
- `src/conversation.py`: bounded in-session chat history
