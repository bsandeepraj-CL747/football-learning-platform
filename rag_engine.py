"""
RAG Engine — chunking, indexing, retrieval, and generation.

Uses FAISS for vector retrieval with sentence-transformers embeddings and
optional OpenAI generation.  Falls back to extractive answering when no
API key is set.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------

def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Return all text from a PDF byte-string.

    Raises ``ValueError`` with a user-friendly message when the file is
    corrupt, encrypted, or otherwise unreadable.
    """
    if not pdf_bytes:
        raise ValueError("The uploaded PDF file is empty.")
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
    except Exception as exc:
        logger.error("Failed to open PDF: %s", exc, exc_info=True)
        raise ValueError(
            "Could not open the PDF — the file may be corrupt or not a valid PDF."
        ) from exc

    try:
        pages = [page.extract_text() or "" for page in reader.pages]
    except Exception as exc:
        logger.error("Failed to extract text from PDF pages: %s", exc, exc_info=True)
        raise ValueError(
            "Could not extract text from the PDF — some pages may be damaged."
        ) from exc

    return "\n".join(pages)


def extract_text_from_txt(raw_bytes: bytes) -> str:
    """Decode a plain-text file, trying UTF-8 then latin-1."""
    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return raw_bytes.decode("latin-1")


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_text(
    text: str,
    source: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[dict[str, Any]]:
    """Split *text* into overlapping chunks of ~*chunk_size* **characters**."""
    chunks: list[dict[str, Any]] = []
    start = 0
    idx = 0
    while start < len(text):
        end = start + chunk_size
        chunk_str = text[start:end].strip()
        if chunk_str:
            chunks.append(
                {"text": chunk_str, "source": source, "chunk_index": idx}
            )
            idx += 1
        step = chunk_size - chunk_overlap
        if step <= 0:
            step = 1
        start += step
    return chunks


# ---------------------------------------------------------------------------
# RAG Engine
# ---------------------------------------------------------------------------

_INDEX_DIR = "faiss_index"
_EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")


class RAGEngine:
    """RAG engine backed by FAISS vector retrieval."""

    def __init__(self) -> None:
        self.documents: list[dict[str, Any]] = []  # flat list of chunk dicts
        self._index: faiss.IndexFlatL2 | None = None
        self._embedder: SentenceTransformer | None = None

    def _get_embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = SentenceTransformer(_EMBED_MODEL)
        return self._embedder

    # -- document management -------------------------------------------------

    def add_document(
        self,
        filename: str,
        text: str,
    ) -> int:
        """Chunk and index already-extracted *text*.  Returns chunk count."""
        chunks = chunk_text(text, source=filename)
        if not chunks:
            return 0

        self.documents.extend(chunks)
        self._rebuild_index()
        return len(chunks)

    def _rebuild_index(self) -> None:
        """Rebuild the FAISS index from all stored chunks."""
        if not self.documents:
            self._index = None
            return
        corpus = [d["text"] for d in self.documents]
        embedder = self._get_embedder()
        vectors = embedder.encode(corpus, show_progress_bar=False)
        vectors = np.array(vectors, dtype="float32")
        dim = vectors.shape[1]
        self._index = faiss.IndexFlatL2(dim)
        self._index.add(vectors)

    # -- retrieval -----------------------------------------------------------

    def retrieve(self, question: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Return the *top_k* most relevant chunks for *question*."""
        if self._index is None or not self.documents:
            return []
        embedder = self._get_embedder()
        q_vec = embedder.encode([question], show_progress_bar=False)
        q_vec = np.array(q_vec, dtype="float32")
        distances, indices = self._index.search(q_vec, min(top_k, len(self.documents)))
        results = []
        for rank, i in enumerate(indices[0]):
            if i < 0:
                continue
            doc = dict(self.documents[i])
            doc["score"] = float(1.0 / (1.0 + distances[0][rank]))
            results.append(doc)
        return results

    # -- generation ----------------------------------------------------------

    def _generate_with_llm(
        self, question: str, context: str
    ) -> str | None:
        """Try to call an OpenAI-compatible API.  Returns None on failure."""
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            logger.info("No OPENAI_API_KEY set — falling back to extractive answering.")
            return None
        try:
            from openai import OpenAI  # type: ignore[import-untyped]

            client = OpenAI(
                api_key=api_key,
                base_url=os.getenv(
                    "OPENAI_BASE_URL", "https://api.openai.com/v1"
                ),
            )
            model = os.getenv("LLM_MODEL", "gpt-3.5-turbo")
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Answer the user's question using ONLY the "
                            "provided context.  If the context does not "
                            "contain the answer, say so."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Context:\n{context}\n\n"
                            f"Question: {question}"
                        ),
                    },
                ],
                temperature=0.2,
                max_tokens=512,
            )
            return resp.choices[0].message.content
        except Exception as exc:  # noqa: BLE001
            logger.error("LLM generation failed: %s", exc, exc_info=True)
            return f"[LLM error: {exc}]"

    @staticmethod
    def _extractive_answer(question: str, chunks: list[dict[str, Any]]) -> str:
        """Simple extractive fallback — return the best-matching sentences."""
        if not chunks:
            return "No relevant documents found.  Please upload some first."
        sentences: list[str] = []
        for c in chunks:
            sentences.extend(re.split(r"(?<=[.!?])\s+", c["text"]))
        q_words = set(question.lower().split())
        scored = []
        for s in sentences:
            overlap = len(q_words & set(s.lower().split()))
            if overlap:
                scored.append((overlap, s))
        scored.sort(key=lambda x: x[0], reverse=True)
        if scored:
            return " ".join(s for _, s in scored[:3])
        return chunks[0]["text"]

    # -- public query --------------------------------------------------------

    def query(
        self, question: str, top_k: int = 3
    ) -> dict[str, Any]:
        """End-to-end: retrieve chunks, generate answer, return both."""
        chunks = self.retrieve(question, top_k=top_k)
        context = "\n\n".join(c["text"] for c in chunks)

        answer = self._generate_with_llm(question, context)
        if answer is None:
            answer = self._extractive_answer(question, chunks)

        return {"answer": answer, "chunks": chunks}

    # -- persistence ---------------------------------------------------------

    def save_index(self, directory: str = _INDEX_DIR) -> None:
        """Persist documents and FAISS index to disk."""
        dirpath = Path(directory)
        dirpath.mkdir(parents=True, exist_ok=True)
        with open(dirpath / "documents.json", "w") as f:
            json.dump(self.documents, f)
        if self._index is not None:
            faiss.write_index(self._index, str(dirpath / "index.faiss"))

    def load_index(self, directory: str = _INDEX_DIR) -> bool:
        """Load a previously saved index.  Returns True on success."""
        dirpath = Path(directory)
        doc_path = dirpath / "documents.json"
        if not doc_path.exists():
            return False
        try:
            with open(doc_path) as f:
                self.documents = json.load(f)
            faiss_path = dirpath / "index.faiss"
            if faiss_path.exists():
                self._index = faiss.read_index(str(faiss_path))
            else:
                self._rebuild_index()
            return True
        except Exception:
            return False

    @property
    def document_sources(self) -> list[str]:
        """Unique source filenames across all chunks."""
        return sorted({d["source"] for d in self.documents})
