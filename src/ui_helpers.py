"""Helper functions for the Streamlit UI so app.py stays small and testable."""

from dataclasses import dataclass
import html
from pathlib import Path
import re

from src.chunker import chunk_documents
from src.config import MAX_FILES
from src.loaders import load_multiple_documents
from src.rag_engine import MissingApiKeyError, RagResponse, load_gemini_api_key
from src.vector_store import Embedder, VectorStore


@dataclass(frozen=True)
class SourcePreviewItem:
    """A source chunk paired with its matching evidence sentences for highlighting."""

    source_file: str
    location: str
    score: float
    chunk_text: str
    evidence_sentences: list[str]


def has_env_api_key(dotenv_path: Path | str | None = None) -> bool:
    """Return True if a non-placeholder GEMINI_API_KEY exists in .env/environment."""
    try:
        load_gemini_api_key(dotenv_path=dotenv_path)
        return True
    except MissingApiKeyError:
        return False


def resolve_session_api_key(
    sidebar_key: str,
    dotenv_path: Path | str | None = None,
) -> str:
    """Use the session-only sidebar key if provided, otherwise fall back to .env."""
    cleaned = sidebar_key.strip()
    if cleaned:
        return cleaned
    return load_gemini_api_key(dotenv_path=dotenv_path)


def validate_upload_batch(
    uploaded_files: list,
    max_files: int = MAX_FILES,
) -> tuple[list[tuple[str, bytes]], str | None]:
    """Validate file count and read uploaded objects into `(filename, bytes)` pairs."""
    if not uploaded_files:
        return [], "Please choose at least one PDF, PowerPoint, or Word file first."

    if len(uploaded_files) > max_files:
        extra = len(uploaded_files) - max_files
        return [], (
            f"You selected {len(uploaded_files)} files, but the maximum is {max_files} files "
            f"at a time. Please remove {extra} file(s) and try again."
        )

    pairs: list[tuple[str, bytes]] = []
    for item in uploaded_files:
        if isinstance(item, tuple) and len(item) == 2:
            pairs.append((str(item[0]), bytes(item[1])))
        else:
            pairs.append((item.name, item.getvalue()))
    return pairs, None


def index_uploaded_files(
    file_pairs: list[tuple[str, bytes]],
    embedder: Embedder,
) -> tuple[VectorStore | None, list[str], list[str], int]:
    """Extract, chunk, and index uploaded files into a fresh FAISS VectorStore."""
    units, errors = load_multiple_documents(file_pairs)
    if not units:
        return None, [], errors, 0

    chunks = chunk_documents(units)
    if not chunks:
        return None, [], errors + ["No searchable text chunks were produced."], 0

    store = VectorStore(embedder=embedder)
    chunk_count = store.build_index(chunks)
    indexed_files = list(dict.fromkeys(unit.source_file for unit in units))
    return store, indexed_files, errors, chunk_count


def build_source_previews(response: RagResponse) -> list[SourcePreviewItem]:
    """Group verified evidence sentences by chunk for the temporary source preview."""
    if not response.from_documents:
        return []

    evidence_by_chunk: dict[int, list[str]] = {}
    for item in response.evidence:
        evidence_by_chunk.setdefault(item.chunk_id, []).append(item.sentence)

    target_results = [
        r for r in response.retrieved_chunks if r.chunk.chunk_id in evidence_by_chunk
    ]
    if not target_results:
        target_results = response.retrieved_chunks[:2]

    previews: list[SourcePreviewItem] = []
    for result in target_results:
        previews.append(
            SourcePreviewItem(
                source_file=result.chunk.source_file,
                location=result.chunk.location,
                score=result.score,
                chunk_text=result.chunk.text,
                evidence_sentences=evidence_by_chunk.get(result.chunk.chunk_id, []),
            )
        )
    return previews


def highlight_evidence_html(chunk_text: str, evidence_sentences: list[str]) -> str:
    """Escape HTML in `chunk_text` and highlight matching evidence sentences in yellow."""
    escaped_text = html.escape(chunk_text)

    unique_sentences = sorted(
        {s.strip() for s in evidence_sentences if s and s.strip()},
        key=len,
        reverse=True,
    )
    if unique_sentences:
        escaped_targets = [re.escape(html.escape(sentence)) for sentence in unique_sentences]
        pattern = re.compile("|".join(escaped_targets))
        escaped_text = pattern.sub(
            lambda m: (
                '<mark style="background-color: #fff3a3; color: #111111; '
                'padding: 1px 3px; border-radius: 3px;">'
                f"{m.group(0)}</mark>"
            ),
            escaped_text,
        )

    formatted_body = escaped_text.replace("\n", "<br>")
    return (
        '<div style="background-color: #f8f9fa; color: #1f2937; padding: 12px; '
        'border-radius: 6px; border: 1px solid #e5e7eb; line-height: 1.55;">'
        f"{formatted_body}</div>"
    )
