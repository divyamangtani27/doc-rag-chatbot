"""Unit tests for text chunking and metadata preservation."""

import pytest

from src.chunker import chunk_documents, split_text
from src.loaders import DocumentUnit


def test_split_short_text_returns_single_chunk() -> None:
    chunks = split_text("Short paragraph.", chunk_size=100, chunk_overlap=20)
    assert chunks == ["Short paragraph."]


def test_split_empty_text_returns_empty_list() -> None:
    assert split_text("   \n  ", chunk_size=100, chunk_overlap=20) == []


def test_split_long_text_creates_overlapping_chunks() -> None:
    text = "Sentence one explains RAG. Sentence two explains embeddings. Sentence three explains FAISS."
    chunks = split_text(text, chunk_size=50, chunk_overlap=15)

    assert len(chunks) >= 2
    assert all(len(c) <= 50 for c in chunks)
    # Check that adjacent chunks share overlapping characters
    overlap_tail = chunks[0][-10:]
    assert overlap_tail in chunks[1]


def test_split_spaceless_text_makes_forward_progress() -> None:
    text = "A" * 120
    chunks = split_text(text, chunk_size=50, chunk_overlap=10)
    assert len(chunks) == 3


def test_invalid_chunk_parameters_raise_value_error() -> None:
    with pytest.raises(ValueError, match="chunk_size"):
        split_text("hello", chunk_size=0, chunk_overlap=0)

    with pytest.raises(ValueError, match="chunk_overlap"):
        split_text("hello", chunk_size=50, chunk_overlap=50)


def test_chunk_documents_preserves_source_metadata() -> None:
    units = [
        DocumentUnit(
            text="First part of page one. " * 6,
            source_file="guide.pdf",
            location="Page 1",
            file_type="pdf",
        ),
        DocumentUnit(
            text="Slide summary.",
            source_file="deck.pptx",
            location="Slide 3",
            file_type="pptx",
        ),
    ]

    chunks = chunk_documents(units, chunk_size=60, chunk_overlap=10)

    assert len(chunks) >= 3
    assert [c.chunk_id for c in chunks] == list(range(len(chunks)))
    assert chunks[0].source_file == "guide.pdf"
    assert chunks[0].location == "Page 1"
    assert chunks[-1].source_file == "deck.pptx"
    assert chunks[-1].location == "Slide 3"
