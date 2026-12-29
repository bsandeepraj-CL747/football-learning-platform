# RAG Q&A — Document Question Answering

A simple Retrieval-Augmented Generation (RAG) web application built with Python and Streamlit.  
Upload PDF or TXT documents, ask questions, and get answers grounded in your files.

---

## Features

- **Document upload** — drag-and-drop PDF/TXT files; they are chunked and indexed using TF-IDF.
- **Question answering** — type a question, retrieve relevant passages, and get an answer.
- **Source transparency** — expandable panel shows the exact chunks used to generate each answer.
- **Persistent index** — the index is saved to disk and restored on restart.
- **Optional LLM** — set `OPENAI_API_KEY` to use GPT-3.5-turbo for generation; without it, the app returns the most relevant passage directly.

## Tech Stack

| Layer | Tool |
|-------|------|
| UI | Streamlit |
| Retrieval | TF-IDF + cosine similarity (scikit-learn) |
| PDF parsing | PyPDF2 |
| Generation | OpenAI API (optional) / extractive fallback |

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/bsandeepraj-CL747/football-learning-platform.git
cd football-learning-platform

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Enable LLM-generated answers
export OPENAI_API_KEY="sk-..."

# 5. Run the app
streamlit run app.py
```

The app opens at **http://localhost:8501**.

## Project Structure

```
├── app.py              # Streamlit UI — upload, Q&A, source display
├── rag_engine.py       # Backend — chunking, TF-IDF retrieval, generation
├── requirements.txt    # Python dependencies
├── rag_index/          # Auto-created — persisted index & metadata
└── README.md
```

## Configuration

Edit the constants at the top of `rag_engine.py`:

| Variable | Default | Description |
|----------|---------|-------------|
| `CHUNK_SIZE` | 500 | Characters per chunk |
| `CHUNK_OVERLAP` | 50 | Overlap between chunks |
| `TOP_K` | 4 | Chunks retrieved per query |
| `INDEX_DIR` | `rag_index` | Directory for persisted index |

## License

MIT
