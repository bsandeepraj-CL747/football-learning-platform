# 📄 RAG Q&A — Document Question-Answering App

A lightweight **Retrieval-Augmented Generation** (RAG) web application built with Python and Streamlit. Upload PDF or TXT documents, ask questions in natural language, and get answers grounded in your content.

## Features

- **Document upload** — drag-and-drop PDF/TXT files; text is extracted, chunked, and indexed automatically.
- **Question answering** — type a question and get an answer backed by the most relevant document chunks.
- **Dual answering modes** — uses an OpenAI-compatible LLM when an API key is provided; falls back to extractive (keyword-overlap) answering otherwise.
- **Source transparency** — every answer shows the source chunks and relevance scores.
- **Persistence** — indexed documents are saved to disk and restored on restart.

## Tech Stack

| Layer | Technology |
|-------|-----------|
| **Web UI** | [Streamlit](https://streamlit.io/) |
| **Retrieval** | TF-IDF via scikit-learn |
| **Generation** | OpenAI-compatible API (optional) |
| **PDF parsing** | PyPDF2 |
| **Language** | Python 3.10+ |

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/bsandeepraj-CL747/football-learning-platform.git
cd football-learning-platform

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Configure an LLM — copy the example and add your key
cp .env.example .env
# Edit .env and set OPENAI_API_KEY if you want LLM-powered answers.
# Without it the app still works using extractive answering.

# 5. Run the app
streamlit run app.py
```

The app opens at **http://localhost:8501** by default.

## Usage

1. **Upload documents** — use the sidebar file uploader to add PDF or TXT files.
2. **Ask a question** — type your question in the main input field.
3. **Read the answer** — the answer appears with relevance-scored source chunks below it.

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `OPENAI_API_KEY` | No | *(empty)* | API key for an OpenAI-compatible service. Leave empty to use extractive answering. |
| `OPENAI_BASE_URL` | No | `https://api.openai.com/v1` | Base URL for the LLM API (useful for local models or alternative providers). |
| `LLM_MODEL` | No | `gpt-3.5-turbo` | Model name passed to the chat completions endpoint. |

## Project Structure

```
├── app.py              # Streamlit web UI
├── rag_engine.py       # RAG backend (extraction, chunking, retrieval, generation)
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
├── .gitignore          # Git ignore rules
└── faiss_index/        # Runtime — persisted document index (git-ignored)
```

## License

This project is provided as a demo / learning resource.
