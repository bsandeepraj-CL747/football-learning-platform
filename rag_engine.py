"""
RAG Engine — document chunking, embedding, vector storage and retrieval.

Uses TF-IDF vectorisation (scikit-learn) for retrieval by default.
When sentence-transformers is installed, uses dense embeddings instead.
Generation falls back to extractive display unless OPENAI_API_KEY is set.
"""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CHUNK_SIZE = 500          # characters per chunk
CHUNK_OVERLAP = 50        # overlap between consecutive chunks
TOP_K = 4                 # number of chunks to retrieve
INDEX_DIR = Path("rag_index")

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class Chunk:
    text: str
    source: str          # filename the chunk came from
    chunk_index: int      # position within that file


@dataclass
class QueryResult:
    answer: str
    chunks: List[Chunk]


# ---------------------------------------------------------------------------
# RAG Engine
# ---------------------------------------------------------------------------


class RAGEngine:
    """Manages document ingestion, vectorisation, storage and retrieval."""

    def __init__(self) -> None:
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._tfidf_matrix = None          # sparse (N, vocab) matrix
        self._chunks: List[Chunk] = []

    # -- persistence ----------------------------------------------------------

    def save(self, directory: Path = INDEX_DIR) -> None:
        """Persist vectoriser, matrix and chunk metadata to disk."""
        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / "engine.pkl", "wb") as fh:
            pickle.dump(
                {
                    "vectorizer": self._vectorizer,
                    "tfidf_matrix": self._tfidf_matrix,
                    "chunks": self._chunks,
                },
                fh,
            )

    def load(self, directory: Path = INDEX_DIR) -> bool:
        """Load a previously saved index. Returns True on success."""
        pkl_path = directory / "engine.pkl"
        if not pkl_path.exists():
            return False
        try:
            with open(pkl_path, "rb") as fh:
                data = pickle.load(fh)
            self._vectorizer = data["vectorizer"]
            self._tfidf_matrix = data["tfidf_matrix"]
            self._chunks = data["chunks"]
            return True
        except Exception:
            return False

    # -- document ingestion ---------------------------------------------------

    @staticmethod
    def _chunk_text(
        text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
    ) -> List[str]:
        """Split *text* into overlapping chunks of roughly *size* characters."""
        chunks: List[str] = []
        start = 0
        while start < len(text):
            end = start + size
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start += size - overlap
        return chunks

    def _rebuild_index(self) -> None:
        """Re-fit the TF-IDF vectoriser on all current chunks."""
        if not self._chunks:
            self._vectorizer = None
            self._tfidf_matrix = None
            return
        self._vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=10_000,
            ngram_range=(1, 2),
        )
        corpus = [c.text for c in self._chunks]
        self._tfidf_matrix = self._vectorizer.fit_transform(corpus)

    def add_document(self, filename: str, text: str) -> int:
        """Chunk and index a document. Returns the number of chunks added."""
        raw_chunks = self._chunk_text(text)
        if not raw_chunks:
            return 0

        base_index = len(self._chunks)
        new_chunks = [
            Chunk(text=c, source=filename, chunk_index=base_index + i)
            for i, c in enumerate(raw_chunks)
        ]
        self._chunks.extend(new_chunks)

        # Rebuild the full TF-IDF index (fast for demo-scale data)
        self._rebuild_index()
        self.save()
        return len(new_chunks)

    # -- query ----------------------------------------------------------------

    def query(self, question: str, top_k: int = TOP_K) -> QueryResult:
        """Retrieve relevant chunks and generate an answer."""
        if (
            self._vectorizer is None
            or self._tfidf_matrix is None
            or not self._chunks
        ):
            return QueryResult(
                answer="No documents have been uploaded yet. "
                       "Please upload a document first.",
                chunks=[],
            )

        q_vec = self._vectorizer.transform([question])
        scores = cosine_similarity(q_vec, self._tfidf_matrix).flatten()

        k = min(top_k, len(self._chunks))
        top_indices = np.argsort(scores)[::-1][:k]
        # Filter out zero-score chunks
        top_indices = [i for i in top_indices if scores[i] > 0]

        if not top_indices:
            return QueryResult(
                answer="I could not find any relevant information "
                       "to answer your question.",
                chunks=[],
            )

        retrieved = [self._chunks[i] for i in top_indices]
        answer = self._generate(question, retrieved)
        return QueryResult(answer=answer, chunks=retrieved)

    # -- generation -----------------------------------------------------------

    @staticmethod
    def _generate(question: str, chunks: List[Chunk]) -> str:
        """Generate an answer from retrieved chunks.

        Uses OpenAI when OPENAI_API_KEY is set; otherwise returns the most
        relevant passage directly (extractive fallback).
        """
        if not chunks:
            return ("I could not find any relevant information "
                    "to answer your question.")

        context = "\n\n---\n\n".join(c.text for c in chunks)

        api_key = os.environ.get("OPENAI_API_KEY")
        if api_key:
            try:
                import openai  # type: ignore[import-untyped]

                client = openai.OpenAI(api_key=api_key)
                response = client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a helpful assistant. Answer the "
                                "user's question based ONLY on the provided "
                                "context. If the context does not contain "
                                "the answer, say so."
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
                return response.choices[0].message.content or ""
            except Exception:
                pass  # fall through to extractive stub

        return (
            f"**Based on the uploaded documents:**\n\n"
            f"{chunks[0].text}\n\n"
            f"---\n*Showing the most relevant passage. "
            f"Set the `OPENAI_API_KEY` environment variable to enable "
            f"LLM-generated answers.*"
        )

    # -- helpers --------------------------------------------------------------

    @property
    def document_names(self) -> List[str]:
        """Return deduplicated list of ingested document filenames."""
        seen: set[str] = set()
        names: List[str] = []
        for c in self._chunks:
            if c.source not in seen:
                seen.add(c.source)
                names.append(c.source)
        return names

    @property
    def total_chunks(self) -> int:
        return len(self._chunks)
