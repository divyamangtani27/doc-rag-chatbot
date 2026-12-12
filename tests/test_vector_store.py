"""Unit tests for FAISS vector indexing and cosine similarity search."""

import numpy as np
import pytest

from src.chunker import TextChunk
from src.vector_store import VectorStore


class FakeKeywordEmbedder:
    """Tiny deterministic embedder for fast, offline FAISS unit tests."""

    VOCAB = ("python", "faiss", "vector", "pizza", "cheese", "rag")

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            lowered = text.lower()
            rows.append([float(lowered.count(word)) for word in self.VOCAB])
        return np.asarray(rows, dtype=np.float32)


def _sample_chunks() -> list[TextChunk]:
    return [
        TextChunk("Python and FAISS power fast vector search.", "a.pdf", "Page 1", "pdf", 0),
        TextChunk("Pizza with melted cheese is delicious.", "b.docx", "Paragraph 1", "docx", 1),
        TextChunk("RAG combines retrieval with generation.", "c.pptx", "Slide 2", "pptx", 2),
    ]


def test_build_and_search_ranks_best_match_first() -> None:
    store = VectorStore(embedder=FakeKeywordEmbedder())
    count = store.build_index(_sample_chunks())

    assert count == 3
    assert store.size == 3

    results = store.search("How does FAISS vector search in Python work?", top_k=2)

    assert len(results) == 2
    assert results[0].chunk.source_file == "a.pdf"
    assert results[0].chunk.location == "Page 1"
    assert results[0].score == pytest.approx(1.0, abs=1e-5)
    assert results[1].score < results[0].score


def test_search_caps_top_k_to_available_chunks() -> None:
    store = VectorStore(embedder=FakeKeywordEmbedder())
    store.build_index(_sample_chunks())

    results = store.search("pizza cheese", top_k=10)
    assert len(results) == 3
    assert results[0].chunk.source_file == "b.docx"


def test_empty_query_returns_no_results() -> None:
    store = VectorStore(embedder=FakeKeywordEmbedder())
    store.build_index(_sample_chunks())

    assert store.search("   ") == []


def test_build_empty_chunks_raises_value_error() -> None:
    store = VectorStore(embedder=FakeKeywordEmbedder())
    with pytest.raises(ValueError, match="empty"):
        store.build_index([])


def test_search_before_build_raises_runtime_error() -> None:
    store = VectorStore(embedder=FakeKeywordEmbedder())
    with pytest.raises(RuntimeError, match="not been built"):
        store.search("anything")
