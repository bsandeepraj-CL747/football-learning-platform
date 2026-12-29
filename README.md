# RAG Web App

A simple Retrieval-Augmented Generation (RAG) web application — upload documents, ask questions, get answers grounded in your content.

## Features

- **Document upload** — upload PDF or TXT files; they are chunked and embedded into a local vector store.
- **Question answering** — ask a question and get an answer generated from the most relevant chunks.
- **Source display** — every answer shows the source chunks it was built from, so you can verify it.
- **Local vector store** — uses FAISS for fast, file-based similarity search with no external database.

## Tech Stack

| Layer        | Tool                                      |
| ------------ | ----------------------------------------- |
| UI           | Streamlit                                 |
| Embeddings   | sentence-transformers (`all-MiniLM-L6-v2`)|
| Vector store | FAISS (faiss-cpu)                         |
| Generation   | OpenAI API (or any compatible endpoint)   |
| PDF parsing  | PyPDF2                                    |

## Prerequisites

- **Python 3.9+**
- **An OpenAI API key** (or a key for any OpenAI-compatible API, e.g. a local LLM server)

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/bsandeepraj-CL747/football-learning-platform.git
cd football-learning-platform

# 2. Switch to the feature branch
git checkout feature/rag-web-app

# 3. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate

# 4. Install dependencies
pip install -r requirements.txt

# 5. Set up environment variables
cp .env.example .env
# Edit .env and add your OpenAI API key
```

## Running the App

```bash
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`.

## Usage

1. **Upload documents** — use the sidebar to upload one or more PDF or TXT files. The app chunks each file and builds a FAISS index from the embeddings.
2. **Ask a question** — type your question in the input box and press Enter.
3. **Read the answer** — the app retrieves the most relevant chunks, sends them with your question to the LLM, and displays the generated answer along with the source chunks it used.

## Project Structure

```
.
├── app.py                 # Streamlit application entry point
├── requirements.txt       # Python dependencies
├── .env.example           # Environment variable template
├── .gitignore             # Git ignore rules
├── README.md              # This file
└── faiss_index/           # Created at runtime — the FAISS vector index (git-ignored)
```

## Environment Variables

| Variable          | Required | Default                        | Description                              |
| ----------------- | -------- | ------------------------------ | ---------------------------------------- |
| `OPENAI_API_KEY`  | Yes      | —                              | API key for the LLM provider             |
| `OPENAI_BASE_URL` | No       | `https://api.openai.com/v1`    | Base URL (override for compatible APIs)  |
| `LLM_MODEL`       | No       | `gpt-3.5-turbo`               | Model name for generation                |

## Notes

- This is a **demo / learning project**, not a production system. It stores the FAISS index on disk and runs a single-user Streamlit server.
- The first run downloads the `all-MiniLM-L6-v2` embedding model (~80 MB). Subsequent runs use the cached model.
- For large document sets, consider a persistent vector database (e.g. ChromaDB, Pinecone) and a chunking strategy tuned to your content.
