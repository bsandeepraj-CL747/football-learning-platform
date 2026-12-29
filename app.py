"""
RAG Q&A — Streamlit web application.

Upload PDF/TXT documents, ask questions, get answers grounded in your content.
"""

from __future__ import annotations

import streamlit as st
from dotenv import load_dotenv

from rag_engine import RAGEngine

# ---------------------------------------------------------------------------
# Environment & page config
# ---------------------------------------------------------------------------

load_dotenv()

st.set_page_config(
    page_title="RAG Q&A",
    page_icon="📄",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Session state — persist engine across Streamlit reruns
# ---------------------------------------------------------------------------

if "engine" not in st.session_state:
    engine = RAGEngine()
    engine.load_index()  # attempt to restore a saved index from disk
    st.session_state["engine"] = engine

if "uploaded_files" not in st.session_state:
    st.session_state["uploaded_files"] = list(
        st.session_state["engine"].document_sources
    )

engine: RAGEngine = st.session_state["engine"]

# ---------------------------------------------------------------------------
# Sidebar — Document Upload
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("📁 Document Upload")
    st.caption("Upload PDF or TXT files to build your knowledge base.")

    uploaded = st.file_uploader(
        "Choose files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        key="file_uploader",
    )

    if uploaded:
        for f in uploaded:
            # skip files already indexed in this session
            if f.name in st.session_state["uploaded_files"]:
                continue
            try:
                raw = f.read()
                ext = f.name.rsplit(".", 1)[-1].lower() if "." in f.name else ""
                if ext == "pdf":
                    from rag_engine import extract_text_from_pdf
                    text = extract_text_from_pdf(raw)
                else:
                    from rag_engine import extract_text_from_txt
                    text = extract_text_from_txt(raw)
                count = engine.add_document(f.name, text)
                engine.save_index()
                st.session_state["uploaded_files"].append(f.name)
                st.success(f"✅ **{f.name}** — {count} chunk(s) indexed")
            except ValueError as exc:
                st.error(f"❌ **{f.name}** — {exc}")

    # List indexed documents
    if st.session_state["uploaded_files"]:
        st.divider()
        st.subheader("Indexed Documents")
        for name in st.session_state["uploaded_files"]:
            st.markdown(f"- `{name}`")
    else:
        st.info("No documents uploaded yet.")

# ---------------------------------------------------------------------------
# Main area — header
# ---------------------------------------------------------------------------

st.title("📄 RAG Q&A")
st.markdown(
    "Ask a question and get an answer grounded in your uploaded documents.  "
    "Upload files via the **sidebar** to get started."
)
st.divider()

# ---------------------------------------------------------------------------
# Main area — Q&A
# ---------------------------------------------------------------------------

question = st.text_input(
    "Your question",
    placeholder="e.g. What are the key findings in the report?",
    key="question_input",
)

if question:
    if not engine.documents:
        st.warning("⚠️ Upload at least one document before asking a question.")
    else:
        with st.spinner("Searching and generating answer…"):
            result = engine.query(question)

        # -- Answer display --------------------------------------------------
        st.markdown("### Answer")
        st.markdown(
            f'<div style="background:#f0f2f6;padding:1rem 1.25rem;'
            f'border-radius:0.5rem;border-left:4px solid #4A90D9;'
            f'margin-bottom:1rem;">{result["answer"]}</div>',
            unsafe_allow_html=True,
        )

        # -- Source chunks ----------------------------------------------------
        chunks = result.get("chunks", [])
        if chunks:
            with st.expander(f"📚 Source Chunks ({len(chunks)})", expanded=False):
                for i, chunk in enumerate(chunks):
                    score_pct = f"{chunk.get('score', 0) * 100:.1f}%"
                    st.markdown(
                        f"**Chunk {chunk['chunk_index']}** from "
                        f"`{chunk['source']}` — relevance {score_pct}"
                    )
                    st.text(chunk["text"][:500])
                    if i < len(chunks) - 1:
                        st.divider()
        else:
            st.info("No matching chunks found for this question.")
