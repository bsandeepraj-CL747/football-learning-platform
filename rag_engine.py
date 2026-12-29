"""
RAG Engine — chunking, indexing, retrieval, and generation.

Uses TF-IDF for retrieval (zero heavy dependencies) with optional OpenAI
generation.  Falls back to extractive answering when no API key is set.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

from PyPDF2 import PdfReader

logger = logging.getLogger(__name__)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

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
    chunk_overlap: int = 50,
) -> list[dict[str, Any]]:
    """Split *text* into overlapping chunks with metadata."""
    words = text.split()
    chunks: list[dict[str, Any]] = []
    start = 0
    idx = 0
    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk_str = " ".join(chunk_words).strip()
        if chunk_str:
            chunks.append(
                {"text": chunk_str, "source": source, "chunk_index": idx}
            )
            idx += 1
        start += chunk_size - chunk_overlap
    return chunks


# ---------------------------------------------------------------------------
# RAG Engine
# ---------------------------------------------------------------------------

_INDEX_DIR = "faiss_index"  # kept for compat with README naming


class RAGEngine:
    """Lightweight RAG engine backed by TF-IDF retrieval."""

    def __init__(self) -> None:
        self.documents: list[dict[str, Any]] = []  # flat list of chunk dicts
        self._vectorizer: TfidfVectorizer | None = None
        self._tfidf_matrix: Any = None

    # -- document management -------------------------------------------------

    def add_document(
        self,
        filename: str,
        file_bytes: bytes,
    ) -> int:
        """Parse, chunk, and index a single file.  Returns chunk count."""
        ext = Path(filename).suffix.lower()
        if ext == ".pdf":
            text = extract_text_from_pdf(file_bytes)
        elif ext in {".txt", ".text", ".md"}:
            text = extract_text_from_txt(file_bytes)
        else:
            raise ValueError(f"Unsupported file type: {ext}")

        chunks = chunk_text(text, source=filename)
        if not chunks:
            return 0

        self.documents.extend(chunks)
        self._rebuild_index()
        return len(chunks)

    def _rebuild_index(self) -> None:
        """Rebuild the TF-IDF matrix from all stored chunks."""
        if not self.documents:
            self._vectorizer = None
            self._tfidf_matrix = None
            return
        corpus = [d["text"] for d in self.documents]
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._tfidf_matrix = self._vectorizer.fit_transform(corpus)

    # -- retrieval -----------------------------------------------------------

    def retrieve(self, question: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Return the *top_k* most relevant chunks for *question*."""
        if self._vectorizer is None or self._tfidf_matrix is None:
            return []
        q_vec = self._vectorizer.transform([question])
        scores = cosine_similarity(q_vec, self._tfidf_matrix).flatten()
        ranked = scores.argsort()[::-1][:top_k]
        results = []
        for i in ranked:
            if scores[i] > 0:
                doc = dict(self.documents[i])
                doc["score"] = float(scores[i])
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

    def save(self, directory: str = _INDEX_DIR) -> None:
        """Persist documents to disk so the next session can reload."""
        Path(directory).mkdir(parents=True, exist_ok=True)
        with open(Path(directory) / "documents.json", "w") as f:
            json.dump(self.documents, f)

    def load(self, directory: str = _INDEX_DIR) -> bool:
        """Load a previously saved index.  Returns True on success."""
        doc_path = Path(directory) / "documents.json"
        if not doc_path.exists():
            return False
        try:
            with open(doc_path) as f:
                self.documents = json.load(f)
            self._rebuild_index()
            return True
        except Exception:
            return False

    @property
    def document_sources(self) -> list[str]:
        """Unique source filenames across all chunks."""
        return sorted({d["source"] for d in self.documents})
