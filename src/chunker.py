"""Text chunking utilities that split extracted documents into overlapping pieces.

Each chunk retains its original source filename and location (page, slide, or
Word section/paragraph) so retrieved answers always show accurate citations.
"""

from dataclasses import dataclass

from src.config import CHUNK_OVERLAP, CHUNK_SIZE
from src.loaders import DocumentUnit


@dataclass(frozen=True)
class TextChunk:
    """A searchable piece of text paired with its origin metadata."""

    text: str
    source_file: str
    location: str
    file_type: str
    chunk_id: int


def _find_split_point(text: str, start: int, max_end: int) -> int:
    """Find a clean break (paragraph, sentence, or space) before `max_end`."""
    if max_end >= len(text):
        return len(text)

    search_from = start + (max_end - start) // 2
    for separator in ("\n\n", ". ", "\n", " "):
        pos = text.rfind(separator, search_from, max_end)
        if pos != -1:
            return pos + len(separator)

    return max_end


def split_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split `text` into overlapping strings of at most ~`chunk_size` characters."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    total_len = len(cleaned)

    while start < total_len:
        max_end = min(start + chunk_size, total_len)
        split_at = _find_split_point(cleaned, start, max_end)
        piece = cleaned[start:split_at].strip()
        if piece:
            chunks.append(piece)

        if split_at >= total_len:
            break

        # Step backward by `chunk_overlap`, always advancing at least 1 character.
        start = max(split_at - chunk_overlap, start + 1)

    return chunks


def chunk_documents(
    units: list[DocumentUnit],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[TextChunk]:
    """Convert extracted `DocumentUnit`s into `TextChunk`s with preserved citations."""
    all_chunks: list[TextChunk] = []
    chunk_id = 0

    for unit in units:
        for piece in split_text(unit.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
            all_chunks.append(
                TextChunk(
                    text=piece,
                    source_file=unit.source_file,
                    location=unit.location,
                    file_type=unit.file_type,
                    chunk_id=chunk_id,
                )
            )
            chunk_id += 1

    return all_chunks
