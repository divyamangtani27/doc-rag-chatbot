"""Local embeddings and FAISS vector similarity search.

Embeddings turn text into normalized number vectors so similar meanings sit
close together. FAISS indexes those vectors and finds the closest chunks to a
user's question using cosine similarity (inner product on L2-normalized vectors).
"""

from dataclasses import dataclass
from typing import Protocol

import faiss
import numpy as np

from src.chunker import TextChunk
from src.config import EMBEDDING_MODEL_NAME, TOP_K_RESULTS


class Embedder(Protocol):
    """Minimal interface for turning strings into 2D float32 embedding arrays."""

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Convert each string in `texts` into a fixed-length vector."""


class LocalEmbedder:
    """Free CPU-based embedder powered by sentence-transformers."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME) -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        # Load lazily so importing this module stays fast until needed.
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Return float32 embeddings for `texts`."""
        model = self._get_model()
        vectors = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)


@dataclass(frozen=True)
class SearchResult:
    """A retrieved chunk together with its cosine similarity score."""

    chunk: TextChunk
    score: float


class VectorStore:
    """In-memory FAISS index storing text chunks for semantic search."""

    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder: Embedder = embedder or LocalEmbedder()
        self.chunks: list[TextChunk] = []
        self.index: faiss.IndexFlatIP | None = None

    @property
    def size(self) -> int:
        """Number of indexed chunks currently stored."""
        return len(self.chunks)

    def _embed_and_normalize(self, texts: list[str]) -> np.ndarray:
        vectors = np.ascontiguousarray(self.embedder.embed_texts(texts), dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise ValueError("Embedder must return a 2D array with one row per text.")
        faiss.normalize_L2(vectors)
        return vectors

    def build_index(self, chunks: list[TextChunk]) -> int:
        """Embed `chunks` and build a fresh FAISS cosine-similarity index."""
        if not chunks:
            raise ValueError("Cannot build vector index from an empty chunk list.")

        vectors = self._embed_and_normalize([chunk.text for chunk in chunks])
        dimension = vectors.shape[1]

        index = faiss.IndexFlatIP(dimension)
        index.add(vectors)

        self.chunks = list(chunks)
        self.index = index
        return len(self.chunks)

    def search(self, query: str, top_k: int = TOP_K_RESULTS) -> list[SearchResult]:
        """Return the top `top_k` most similar chunks for `query`."""
        if self.index is None or not self.chunks:
            raise RuntimeError("Vector index has not been built yet.")

        cleaned_query = query.strip()
        if not cleaned_query or top_k <= 0:
            return []

        query_vector = self._embed_and_normalize([cleaned_query])
        k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(query_vector, k)

        results: list[SearchResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append(SearchResult(chunk=self.chunks[int(idx)], score=float(score)))

        return results
