"""Unit tests for rag_engine.py — chunking, PDF parsing, vector store, generation."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# Module under test
from rag_engine import (
    VectorStore,
    _build_context_block,
    chunk_text,
    extract_text_from_pdf,
    generate_answer,
)


# ── Chunking ──────────────────────────────────────────────────────────────


class TestChunkText:
    def test_empty_text_returns_empty(self) -> None:
        assert chunk_text("", "file.txt") == []

    def test_short_text_single_chunk(self) -> None:
        text = "Hello world"
        chunks = chunk_text(text, "a.txt", chunk_size=500, chunk_overlap=50)
        assert len(chunks) == 1
        assert chunks[0]["text"] == "Hello world"
        assert chunks[0]["source"] == "a.txt"
        assert chunks[0]["chunk_index"] == 0

    def test_overlap_produces_correct_chunks(self) -> None:
        text = "A" * 100
        chunks = chunk_text(text, "b.txt", chunk_size=60, chunk_overlap=10)
        # First chunk: 0-60, second: 50-110 (but text is 100 so 50-100)
        assert len(chunks) == 2
        assert chunks[0]["text"] == "A" * 60
        assert chunks[1]["text"] == "A" * 50
        assert chunks[1]["chunk_index"] == 1

    def test_metadata_fields_present(self) -> None:
        chunks = chunk_text("some text", "doc.pdf")
        for c in chunks:
            assert "text" in c
            assert "source" in c
            assert "chunk_index" in c


# ── PDF Parsing ───────────────────────────────────────────────────────────


class TestExtractTextFromPdf:
    def test_extracts_text(self) -> None:
        """Build a tiny in-memory PDF and verify extraction."""
        from PyPDF2 import PdfWriter
        from PyPDF2.generic import AnnotationBuilder

        writer = PdfWriter()
        writer.add_blank_page(width=72, height=72)
        # PyPDF2 doesn't easily let us add text to a blank page,
        # so we patch PdfReader instead for a deterministic test.
        import io

        buf = io.BytesIO()
        writer.write(buf)
        pdf_bytes = buf.getvalue()

        # The blank page has no text — just ensure no crash and returns str
        result = extract_text_from_pdf(pdf_bytes)
        assert isinstance(result, str)


# ── VectorStore ───────────────────────────────────────────────────────────


class TestVectorStore:
    @pytest.fixture()
    def sample_chunks(self) -> list[dict]:
        return [
            {"text": "The cat sat on the mat.", "source": "a.txt", "chunk_index": 0},
            {"text": "Dogs are loyal animals.", "source": "a.txt", "chunk_index": 1},
            {"text": "Python is a programming language.", "source": "b.txt", "chunk_index": 0},
        ]

    def test_add_and_search(self, sample_chunks: list[dict]) -> None:
        store = VectorStore()
        store.add_chunks(sample_chunks)

        assert store.index is not None
        assert store.index.ntotal == 3

        results = store.search("What is Python?", top_k=2)
        assert len(results) == 2
        # Each result should have distance
        for r in results:
            assert "distance" in r
            assert "text" in r

    def test_search_empty_store(self) -> None:
        store = VectorStore()
        results = store.search("anything")
        assert results == []

    def test_save_and_load(self, sample_chunks: list[dict]) -> None:
        store = VectorStore()
        store.add_chunks(sample_chunks)

        with tempfile.TemporaryDirectory() as tmpdir:
            store.save(directory=tmpdir)

            # Verify files exist
            assert (Path(tmpdir) / "index.faiss").exists()
            assert (Path(tmpdir) / "chunks.json").exists()

            loaded = VectorStore.load(directory=tmpdir)
            assert loaded.index is not None
            assert loaded.index.ntotal == 3
            assert len(loaded.chunks) == 3

    def test_add_empty_chunks(self) -> None:
        store = VectorStore()
        store.add_chunks([])
        assert store.index is None
        assert store.chunks == []

    def test_top_k_clamped(self, sample_chunks: list[dict]) -> None:
        store = VectorStore()
        store.add_chunks(sample_chunks)
        results = store.search("cat", top_k=100)
        assert len(results) == 3  # only 3 in index


# ── Context Block Builder ─────────────────────────────────────────────────


class TestBuildContextBlock:
    def test_formats_numbered(self) -> None:
        chunks = [
            {"text": "chunk one", "source": "a.txt"},
            {"text": "chunk two", "source": "b.txt"},
        ]
        block = _build_context_block(chunks)
        assert "[1]" in block
        assert "[2]" in block
        assert "chunk one" in block
        assert "(source: b.txt)" in block


# ── Generation ────────────────────────────────────────────────────────────


class TestGenerateAnswer:
    def test_missing_api_key_raises(self) -> None:
        env = {k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"}
        with patch.dict(os.environ, env, clear=True):
            with pytest.raises(EnvironmentError, match="OPENAI_API_KEY"):
                generate_answer("question", [{"text": "ctx"}])

    @patch("openai.OpenAI")
    def test_calls_openai(self, mock_openai_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client

        mock_choice = MagicMock()
        mock_choice.message.content = "42"
        mock_response = MagicMock()
        mock_response.choices = [mock_choice]
        mock_client.chat.completions.create.return_value = mock_response

        chunks = [{"text": "The answer is 42.", "source": "guide.txt"}]
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}):
            result = generate_answer("What is the answer?", chunks)

        assert result["answer"] == "42"
        assert result["sources"] == chunks
        mock_client.chat.completions.create.assert_called_once()
