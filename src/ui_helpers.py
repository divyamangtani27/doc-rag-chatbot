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


MAX_VISIBLE_CHIPS = 5


@dataclass(frozen=True)
class SourcePreviewItem:
    """A source chunk paired with its matching evidence sentences for highlighting."""

    source_file: str
    location: str
    score: float
    chunk_text: str
    evidence_sentences: list[str]


@dataclass(frozen=True)
class CitationItem:
    """A compact clickable citation chip and its backing passage preview."""

    label: str
    source_file: str
    location: str
    score: float
    chunk_text: str
    evidence_sentences: list[str]


@dataclass(frozen=True)
class IndexedBundle:
    """Complete indexing result including grouped units for summaries & mind maps."""

    vector_store: VectorStore | None
    indexed_files: list[str]
    units_by_file: dict[str, list[DocumentUnit]]
    errors: list[str]
    chunk_count: int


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


def group_units_by_file(units: list[DocumentUnit]) -> dict[str, list[DocumentUnit]]:
    """Group extracted `DocumentUnit`s by source filename while preserving order."""
    grouped: dict[str, list[DocumentUnit]] = {}
    for unit in units:
        grouped.setdefault(unit.source_file, []).append(unit)
    return grouped


def index_uploaded_bundle(
    file_pairs: list[tuple[str, bytes]],
    embedder: Embedder,
    progress_callback: ProgressCallback | None = None,
) -> IndexedBundle:
    """Extract, chunk, and index uploaded files, returning store + grouped units."""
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
        return IndexedBundle(None, [], {}, errors, 0)

    if progress_callback is not None:
        progress_callback(0.65, "Splitting into chunks...")
    chunks = chunk_documents(all_units)
    if not chunks:
        return IndexedBundle(
            None,
            [],
            {},
            errors + ["No searchable text chunks were produced."],
            0,
        )

    if progress_callback is not None:
        progress_callback(0.85, "Building search index...")
    store = VectorStore(embedder=embedder)
    chunk_count = store.build_index(chunks)
    units_by_file = group_units_by_file(all_units)
    indexed_files = list(units_by_file.keys())

    if progress_callback is not None:
        progress_callback(
            1.0,
            f"Ready: {len(indexed_files)} document(s), {chunk_count} chunks",
        )
    return IndexedBundle(store, indexed_files, units_by_file, errors, chunk_count)


def index_uploaded_files(
    file_pairs: list[tuple[str, bytes]],
    embedder: Embedder,
    progress_callback: ProgressCallback | None = None,
) -> tuple[VectorStore | None, list[str], list[str], int]:
    """Extract, chunk, and index uploaded files with optional progress updates."""
    bundle = index_uploaded_bundle(
        file_pairs,
        embedder=embedder,
        progress_callback=progress_callback,
    )
    return bundle.vector_store, bundle.indexed_files, bundle.errors, bundle.chunk_count


SummaryCacheKey = tuple[str, str, int | None, int | None, str]


def make_summary_cache_key(
    source_file: str,
    scope: str,
    start_num: int | None,
    end_num: int | None,
    style: str,
) -> SummaryCacheKey:
    """Build a deterministic session-cache key for summaries and mind maps."""
    if scope == "whole":
        return (source_file, "whole", None, None, style)
    return (source_file, "range", start_num, end_num, style)


def find_cached_entry_for_file(cache: dict, source_file: str):
    """Return `(key, value)` for `source_file` in `cache`, preferring whole-doc entries."""
    matches = [(k, v) for k, v in cache.items() if isinstance(k, tuple) and k[0] == source_file]
    if not matches:
        return None
    for key, val in matches:
        if len(key) >= 2 and key[1] == "whole":
            return key, val
    return matches[-1]


def format_single_file_chip_html(filename: str) -> str:
    """Render one compact teal source chip for a summarized file."""
    return (
        '<span style="display: inline-block; background-color: #ccfbf1; color: #115e59; '
        "border: 1px solid #99f6e4; padding: 3px 12px; margin: 4px 0 8px 0; "
        'border-radius: 999px; font-size: 0.9rem; font-weight: 600;">'
        f"{html.escape(filename)}</span>"
    )


def format_glued_page_warnings(units_by_file: dict[str, list[DocumentUnit]]) -> list[str]:
    """Build visible UI warnings for any PDF pages that still have missing spaces."""
    warnings: list[str] = []
    for filename, units in units_by_file.items():
        glued_locations = [unit.location for unit in units if unit.is_glued]
        if not glued_locations:
            continue
        pages_list = ", ".join(glued_locations)
        warnings.append(
            f"Some pages of this PDF ({filename}) have missing spaces ({pages_list}). "
            "Search and summaries may be weaker for those pages."
        )
    return warnings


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


def build_citation_items(response: RagResponse) -> list[CitationItem]:
    """Build compact, deduplicated clickable citations from a grounded RagResponse."""
    if not response.from_documents:
        return []

    evidence_by_key: dict[tuple[str, str], list[str]] = {}
    for item in response.evidence:
        key = (item.source_file, item.location)
        bucket = evidence_by_key.setdefault(key, [])
        if item.sentence not in bucket:
            bucket.append(item.sentence)

    best_chunk_by_key: dict[tuple[str, str], tuple[str, float]] = {}
    for result in response.retrieved_chunks:
        key = (result.chunk.source_file, result.chunk.location)
        prev = best_chunk_by_key.get(key)
        if prev is None or result.score > prev[1]:
            best_chunk_by_key[key] = (result.chunk.text, result.score)

    citations: list[CitationItem] = []
    seen: set[tuple[str, str]] = set()
    for src in response.sources:
        key = (src.source_file, src.location)
        if key in seen:
            continue
        seen.add(key)
        chunk_text, score = best_chunk_by_key.get(key, (src.snippet, src.score))
        citations.append(
            CitationItem(
                label=f"{src.source_file} · {src.location}",
                source_file=src.source_file,
                location=src.location,
                score=score,
                chunk_text=chunk_text,
                evidence_sentences=evidence_by_key.get(key, []),
            )
        )
    return citations


def split_citation_chips(
    citations: list[CitationItem],
    max_visible: int = MAX_VISIBLE_CHIPS,
) -> tuple[list[CitationItem], list[CitationItem]]:
    """Split citations into visible chips (up to `max_visible`) and overflow chips."""
    if max_visible <= 0:
        return [], list(citations)
    return citations[:max_visible], citations[max_visible:]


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
