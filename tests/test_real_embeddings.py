"""Integration test using the real local all-MiniLM-L6-v2 embedding model."""

from src.chunker import TextChunk
from src.vector_store import VectorStore


def test_real_minilm_ranks_automobile_closer_to_car_than_pizza() -> None:
    store = VectorStore()  # Uses LocalEmbedder("all-MiniLM-L6-v2")
    chunks = [
        TextChunk("An automobile requires routine maintenance.", "auto.pdf", "Page 1", "pdf", 0),
        TextChunk("A slice of pepperoni pizza with extra cheese.", "food.docx", "Paragraph 1", "docx", 1),
    ]
    store.build_index(chunks)

    results = store.search("car", top_k=2)

    assert len(results) == 2
    assert results[0].chunk.source_file == "auto.pdf"
    assert results[0].score > results[1].score
