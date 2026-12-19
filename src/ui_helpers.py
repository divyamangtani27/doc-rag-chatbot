"""Helper functions for the Streamlit UI so app.py stays small and testable."""

from dataclasses import dataclass
import html
from pathlib import Path
import re
from typing import Callable

from src.chunker import chunk_documents
from src.config import MAX_FILES
from src.loaders import DocumentLoadError, DocumentUnit, load_document
from src.rag_engine import (
    SUMMARY_LABEL,
    MissingApiKeyError,
    RagResponse,
    is_summary_request,
    load_gemini_api_key,
)
from src.vector_store import Embedder, VectorStore

ProgressCallback = Callable[[float, str], None]

EXAMPLE_QUESTIONS: tuple[str, ...] = (
    "What are the main takeaways in these documents?",
    "What specific numbers, dates, or methods are mentioned?",
    "Explain the key points covered in the slides or notes.",
)

NOT_FOUND_MESSAGE = "I couldn't find this in your uploaded documents."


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


def format_not_found_detail(response: RagResponse) -> str:
    """Format the friendly 'not found' message including match score and threshold."""
    if response.top_score < response.relevance_threshold:
        return (
            f"{NOT_FOUND_MESSAGE} "
            f"(Closest match {response.top_score:.2f}, needed {response.relevance_threshold:.2f})"
        )
    return (
        f"{NOT_FOUND_MESSAGE} "
        f"(Closest match {response.top_score:.2f}, threshold {response.relevance_threshold:.2f} "
        "— retrieved passages did not answer the question)"
    )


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
    progress_callback: ProgressCallback | None = None,
) -> tuple[VectorStore | None, list[str], list[str], int]:
    """Extract, chunk, and index uploaded files with optional progress updates."""
    total = len(file_pairs)
    all_units: list[DocumentUnit] = []
    errors: list[str] = []

    for idx, (filename, file_bytes) in enumerate(file_pairs, start=1):
        if progress_callback is not None:
            pct = 0.05 + 0.50 * ((idx - 1) / max(total, 1))
            progress_callback(pct, f"Reading file {idx} of {total}: {filename}...")
        try:
            all_units.extend(load_document(filename, file_bytes))
        except DocumentLoadError as exc:
            errors.append(str(exc))

    if not all_units:
        return None, [], errors, 0

    if progress_callback is not None:
        progress_callback(0.65, "Splitting into chunks...")
    chunks = chunk_documents(all_units)
    if not chunks:
        return None, [], errors + ["No searchable text chunks were produced."], 0

    if progress_callback is not None:
        progress_callback(0.85, "Building search index...")
    store = VectorStore(embedder=embedder)
    chunk_count = store.build_index(chunks)
    indexed_files = list(dict.fromkeys(unit.source_file for unit in all_units))

    if progress_callback is not None:
        progress_callback(
            1.0,
            f"Ready: {len(indexed_files)} document(s), {chunk_count} chunks",
        )
    return store, indexed_files, errors, chunk_count


def format_source_attribution(response: RagResponse) -> tuple[str, list[str]]:
    """Return `(summary_line, source_chip_labels)` for a RagResponse."""
    if not response.from_documents:
        return "Not found in any uploaded document", []

    chips: list[str] = []
    seen: set[tuple[str, str]] = set()
    for src in response.sources:
        key = (src.source_file, src.location)
        if key in seen:
            continue
        seen.add(key)
        chips.append(f"{src.source_file} ({src.location})")

    if not chips:
        return "Found in your uploaded documents", []
    return f"Found in: {', '.join(chips)}", chips


def format_source_chips_html(chips: list[str]) -> str:
    """Render source attribution chips as safe, readable HTML pills."""
    if not chips:
        return ""
    pills = "".join(
        '<span style="display: inline-block; background-color: #ccfbf1; color: #115e59; '
        "border: 1px solid #99f6e4; padding: 3px 10px; margin: 3px 6px 3px 0; "
        'border-radius: 999px; font-size: 0.88rem; font-weight: 500;">'
        f"{html.escape(chip)}</span>"
        for chip in chips
    )
    return (
        '<div style="margin: 6px 0 8px 0;">'
        '<span style="font-weight: 600; color: #0f172a; margin-right: 6px;">Found in:</span>'
        f"{pills}</div>"
    )


def build_source_previews(response: RagResponse) -> list[SourcePreviewItem]:
    """Group verified evidence sentences by chunk for the temporary source preview."""
    if not response.from_documents or response.label == SUMMARY_LABEL:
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
        '<div style="background-color: #f8fafc; color: #0f172a; padding: 12px 14px; '
        'border-radius: 8px; border: 1px solid #cbd5e1; line-height: 1.6; font-size: 0.96rem;">'
        f"{formatted_body}</div>"
    )
