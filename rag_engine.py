"""
RAG Engine — Document processing, embedding, retrieval, and generation.

A self-contained module (no Streamlit dependency) that provides:
- PDF/TXT text extraction
- Text chunking with overlap
- Embedding via sentence-transformers (all-MiniLM-L6-v2)
- FAISS-based vector indexing and retrieval
- LLM-based answer generation via OpenAI-compatible API
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any, Optional

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50
DEFAULT_TOP_K = 5
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
INDEX_DIR = "faiss_index"

# ---------------------------------------------------------------------------
# Module-level lazy singletons
# ---------------------------------------------------------------------------

_embedding_model: Optional[SentenceTransformer] = None


def _get_embedding_model() -> SentenceTransformer:
    """Return (and cache) the sentence-transformer model."""
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedding_model


# ---------------------------------------------------------------------------
# 1. PDF Parsing
# ---------------------------------------------------------------------------


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Extract plain text from PDF file bytes using PyPDF2.

    Args:
        pdf_bytes: Raw bytes of a PDF file.

    Returns:
        Concatenated text from all pages.
    """
    from PyPDF2 import PdfReader

    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages: list[str] = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text)
    return "\n".join(pages)


# ---------------------------------------------------------------------------
# 2. Document Processing — Chunking
# ---------------------------------------------------------------------------


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Split *text* into overlapping chunks and return metadata dicts.

    Args:
        text: The full document text.
        source: Source filename (stored in metadata).
        chunk_size: Target character length per chunk.
        chunk_overlap: Number of overlapping characters between consecutive chunks.

    Returns:
        A list of dicts, each with keys ``text``, ``source``, and ``chunk_index``.
    """
    if not text:
        return []

    chunks: list[dict[str, Any]] = []
    start = 0
    idx = 0
    while start < len(text):
        end = start + chunk_size
        chunk_text_slice = text[start:end]
        chunks.append(
            {
                "text": chunk_text_slice,
                "source": source,
                "chunk_index": idx,
            }
        )
        idx += 1
        start += chunk_size - chunk_overlap
    return chunks


# ---------------------------------------------------------------------------
# 3. Embedding & Indexing (FAISS)
# ---------------------------------------------------------------------------


class VectorStore:
    """Wraps a FAISS IndexFlatL2 index with parallel chunk metadata."""

    def __init__(self) -> None:
        self.index: Optional[faiss.IndexFlatL2] = None
        self.chunks: list[dict[str, Any]] = []

    # -- mutators -----------------------------------------------------------

    def add_chunks(self, chunks: list[dict[str, Any]]) -> None:
        """Embed *chunks* and add them to the FAISS index.

        Args:
            chunks: List of chunk dicts (must contain ``text`` key).
        """
        if not chunks:
            return

        model = _get_embedding_model()
        texts = [c["text"] for c in chunks]
        embeddings: np.ndarray = model.encode(texts, show_progress_bar=False)
        embeddings = np.array(embeddings, dtype="float32")

        if self.index is None:
            dim = embeddings.shape[1]
            self.index = faiss.IndexFlatL2(dim)

        self.index.add(embeddings)
        self.chunks.extend(chunks)

    # -- persistence --------------------------------------------------------

    def save(self, directory: str = INDEX_DIR) -> None:
        """Persist the FAISS index and chunk metadata to *directory*."""
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)

        if self.index is not None:
            faiss.write_index(self.index, str(path / "index.faiss"))

        with open(path / "chunks.json", "w", encoding="utf-8") as fh:
            json.dump(self.chunks, fh, ensure_ascii=False)

    @classmethod
    def load(cls, directory: str = INDEX_DIR) -> "VectorStore":
        """Load a previously saved VectorStore from *directory*."""
        path = Path(directory)
        store = cls()

        index_path = path / "index.faiss"
        chunks_path = path / "chunks.json"

        if index_path.exists():
            store.index = faiss.read_index(str(index_path))

        if chunks_path.exists():
            with open(chunks_path, "r", encoding="utf-8") as fh:
                store.chunks = json.load(fh)

        return store

    # -- retrieval ----------------------------------------------------------

    def search(
        self, query: str, top_k: int = DEFAULT_TOP_K
    ) -> list[dict[str, Any]]:
        """Embed *query* and return the *top_k* nearest chunks.

        Each returned dict contains the original chunk fields plus a
        ``distance`` key (L2 distance — lower is more similar).

        Args:
            query: The user's question.
            top_k: Number of results to return.

        Returns:
            List of chunk dicts with ``distance`` added.
        """
        if self.index is None or self.index.ntotal == 0:
            return []

        model = _get_embedding_model()
        query_vec: np.ndarray = model.encode([query], show_progress_bar=False)
        query_vec = np.array(query_vec, dtype="float32")

        k = min(top_k, self.index.ntotal)
        distances, indices = self.index.search(query_vec, k)

        results: list[dict[str, Any]] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            result = dict(self.chunks[idx])
            result["distance"] = float(dist)
            results.append(result)
        return results


# ---------------------------------------------------------------------------
# 4. Generation (OpenAI-compatible API)
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's question based ONLY on "
    "the provided context. If the context does not contain enough information "
    "to answer, say so clearly. Do not make up facts."
)


def _build_context_block(chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks into a numbered context block for the prompt."""
    parts: list[str] = []
    for i, chunk in enumerate(chunks, 1):
        source = chunk.get("source", "unknown")
        parts.append(f"[{i}] (source: {source})\n{chunk['text']}")
    return "\n\n".join(parts)


def generate_answer(
    query: str,
    chunks: list[dict[str, Any]],
    model: str = "gpt-3.5-turbo",
) -> dict[str, Any]:
    """Generate an answer using an OpenAI-compatible chat API.

    Reads ``OPENAI_API_KEY`` (required) and ``OPENAI_BASE_URL`` (optional)
    from the environment.

    Args:
        query: The user's question.
        chunks: Retrieved context chunks (each must have ``text``).
        model: Model identifier to pass to the API.

    Returns:
        A dict with keys ``answer`` (str) and ``sources`` (the chunks used).

    Raises:
        EnvironmentError: If ``OPENAI_API_KEY`` is not set.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY environment variable is not set."
        )

    from openai import OpenAI

    client_kwargs: dict[str, Any] = {"api_key": api_key}
    base_url = os.environ.get("OPENAI_BASE_URL")
    if base_url:
        client_kwargs["base_url"] = base_url

    client = OpenAI(**client_kwargs)

    context_block = _build_context_block(chunks)
    user_message = (
        f"Context:\n{context_block}\n\n---\nQuestion: {query}\nAnswer:"
    )

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.2,
    )

    answer_text = response.choices[0].message.content or ""
    return {"answer": answer_text.strip(), "sources": chunks}
