"""
RAG Q&A — Streamlit web application.

Upload PDF / TXT documents, ask questions, get answers grounded in your files.
"""

from __future__ import annotations

import streamlit as st
from PyPDF2 import PdfReader

from rag_engine import RAGEngine

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="RAG Q&A",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Session state — persist engine across Streamlit reruns
# ---------------------------------------------------------------------------

if "rag_engine" not in st.session_state:
    engine = RAGEngine()
    engine.load()  # attempt to restore a previously saved index
    st.session_state["rag_engine"] = engine

engine: RAGEngine = st.session_state["rag_engine"]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def extract_text_from_pdf(file) -> str:
    """Read all pages of a PDF and return the concatenated text."""
    reader = PdfReader(file)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def extract_text_from_txt(file) -> str:
    """Decode a plain-text upload."""
    return file.read().decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Sidebar — Document Upload
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("📁 Document Upload")
    st.caption("Upload PDF or TXT files to build your knowledge base.")

    uploaded_files = st.file_uploader(
        "Choose files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        key="file_uploader",
    )

    if uploaded_files:
        for uf in uploaded_files:
            # skip files already ingested this session
            if uf.name in engine.document_names:
                continue

            with st.spinner(f"Processing **{uf.name}** …"):
                if uf.name.lower().endswith(".pdf"):
                    text = extract_text_from_pdf(uf)
                else:
                    text = extract_text_from_txt(uf)

                if not text.strip():
                    st.warning(f"⚠️ **{uf.name}** appears to be empty — skipped.")
                    continue

                n_chunks = engine.add_document(uf.name, text)
                st.success(f"✅ **{uf.name}** — {n_chunks} chunks indexed.")

    # List of ingested documents
    st.divider()
    st.subheader("📚 Indexed Documents")
    doc_names = engine.document_names
    if doc_names:
        for name in doc_names:
            st.markdown(f"- {name}")
        st.caption(f"{engine.total_chunks} total chunks in the index.")
    else:
        st.info("No documents uploaded yet.")

# ---------------------------------------------------------------------------
# Main area — Header
# ---------------------------------------------------------------------------

st.title("📄 RAG Q&A")
st.markdown(
    "Ask a question about your uploaded documents. "
    "The app retrieves relevant passages and generates an answer."
)
st.divider()

# ---------------------------------------------------------------------------
# Main area — Question & Answer
# ---------------------------------------------------------------------------

question = st.text_input(
    "Your question",
    placeholder="e.g. What are the key findings in the report?",
    key="question_input",
)

if question:
    with st.spinner("Searching documents and generating answer …"):
        result = engine.query(question)

    # -- Answer ---------------------------------------------------------------
    st.markdown("### 💬 Answer")
    st.markdown(
        f'<div style="background:#f8f9fa;border-left:4px solid #4A90D9;'
        f'padding:1rem 1.25rem;border-radius:6px;margin-bottom:1rem;">'
        f"{result.answer}</div>",
        unsafe_allow_html=True,
    )

    # -- Source chunks --------------------------------------------------------
    if result.chunks:
        with st.expander(f"📎 Source Chunks ({len(result.chunks)})", expanded=False):
            for i, chunk in enumerate(result.chunks):
                st.markdown(
                    f"**Chunk {i + 1}** — *{chunk.source}* "
                    f"(index {chunk.chunk_index})"
                )
                st.code(chunk.text, language=None)
    else:
        st.info("No source chunks were retrieved.")
else:
    st.markdown(
        '<p style="color:#888;font-style:italic;">'
        "⬆️ Upload documents in the sidebar, then type a question above.</p>",
        unsafe_allow_html=True,
    )
