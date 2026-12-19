"""Map-reduce document summarizer for PDF, PowerPoint, and Word files.

Long documents are split into ~6,000-character batches, summarized one batch at
a time (map), and combined into one structured Markdown summary (reduce), while
capping total Gemini map calls to protect free-tier quotas.
"""

from dataclasses import dataclass
import html
import re
from typing import Literal

from src.config import MAX_SUMMARY_MAP_CALLS, SUMMARY_BATCH_CHAR_LIMIT
from src.loaders import DocumentUnit
from src.rag_engine import LLMClient, StatusCallback

SummaryScope = Literal["whole", "range"]
SummaryStyle = Literal["Short", "Detailed"]


class SummaryRangeError(ValueError):
    """Raised when the requested page, slide, or section range is invalid."""


@dataclass(frozen=True)
class SummaryResult:
    """Structured Markdown summary and coverage metadata for one document."""

    source_file: str
    scope_label: str
    style: str
    markdown: str
    covered_units_count: int
    total_units_count: int
    unit_noun: str
    covered_locations: list[str]
    summarized_parts: int
    total_parts: int
    was_sampled: bool
    sampling_note: str | None


def _unit_noun(units: list[DocumentUnit]) -> str:
    if not units:
        return "sections"
    file_type = units[0].file_type
    if file_type == "pdf":
        return "pages"
    if file_type == "pptx":
        return "slides"
    return "sections"


def _unit_number(unit: DocumentUnit, fallback_index: int) -> int:
    """Extract numeric page/slide number from `unit.location`, or use sequential index."""
    if unit.file_type in ("pdf", "pptx"):
        match = re.search(r"\b(?:Page|Slide)\s+(\d+)\b", unit.location)
        if match:
            return int(match.group(1))
    return fallback_index


def get_document_bounds(units: list[DocumentUnit]) -> tuple[int, int, str]:
    """Return `(min_number, max_number, unit_noun)` for a document's units."""
    if not units:
        raise SummaryRangeError("No readable units were found for this document.")
    numbers = [_unit_number(unit, idx) for idx, unit in enumerate(units, start=1)]
    return min(numbers), max(numbers), _unit_noun(units)


def filter_units_by_scope(
    units: list[DocumentUnit],
    scope: SummaryScope,
    start_num: int | None = None,
    end_num: int | None = None,
) -> tuple[list[DocumentUnit], str, int, str]:
    """Validate `scope` and return `(selected_units, scope_label, total_units, noun)`."""
    min_num, max_num, noun = get_document_bounds(units)
    total_count = max_num if noun in ("pages", "slides") else len(units)

    if scope == "whole":
        return list(units), "Whole document", total_count, noun

    if start_num is None or end_num is None:
        raise SummaryRangeError(f"Please enter both start and end {noun}.")
    if start_num > end_num:
        raise SummaryRangeError(
            f"Invalid {noun} range: start ({start_num}) cannot be greater than end ({end_num})."
        )
    if start_num < min_num or end_num > max_num:
        raise SummaryRangeError(
            f"Range {start_num}–{end_num} is outside the document "
            f"(available {noun}: {min_num}–{max_num})."
        )

    selected = [
        unit
        for idx, unit in enumerate(units, start=1)
        if start_num <= _unit_number(unit, idx) <= end_num
    ]
    if not selected:
        raise SummaryRangeError(
            f"No readable text was found in {noun} {start_num}–{end_num}."
        )

    label = f"{noun.capitalize()} {start_num}–{end_num}"
    return selected, label, total_count, noun


def batch_units(
    units: list[DocumentUnit],
    batch_char_limit: int = SUMMARY_BATCH_CHAR_LIMIT,
) -> list[list[DocumentUnit]]:
    """Group consecutive units into batches of roughly `batch_char_limit` characters."""
    if not units:
        return []
    if batch_char_limit <= 0:
        raise ValueError("batch_char_limit must be positive.")

    batches: list[list[DocumentUnit]] = []
    current_batch: list[DocumentUnit] = []
    current_len = 0

    for unit in units:
        block_len = len(unit.location) + len(unit.text) + 6
        if current_batch and current_len + block_len > batch_char_limit:
            batches.append(current_batch)
            current_batch = [unit]
            current_len = block_len
        else:
            current_batch.append(unit)
            current_len += block_len

    if current_batch:
        batches.append(current_batch)
    return batches


def sample_batches(
    batches: list[list[DocumentUnit]],
    max_batches: int = MAX_SUMMARY_MAP_CALLS,
) -> tuple[list[list[DocumentUnit]], bool]:
    """Keep all batches if <= `max_batches`, else sample evenly across the document."""
    if max_batches <= 0:
        raise ValueError("max_batches must be positive.")
    if len(batches) <= max_batches:
        return list(batches), False

    step = len(batches) / max_batches
    sampled = [batches[int(i * step)] for i in range(max_batches)]
    return sampled, True


def sanitize_summary_markdown(raw_text: str) -> str:
    """Strip unsafe raw HTML and clean up Markdown spacing without altering headings."""
    cleaned = raw_text.strip()
    fence_match = re.match(
        r"^```(?:markdown|md)?\s*(.*?)\s*```$",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fence_match:
        cleaned = fence_match.group(1).strip()

    # Drop script/style blocks completely, then escape any remaining HTML tags.
    cleaned = re.sub(
        r"<(script|style)\b[^>]*>.*?</\1>",
        "",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )
    cleaned = re.sub(
        r"</?[a-zA-Z][^>]*>",
        lambda match: html.escape(match.group(0)),
        cleaned,
    )

    # Ensure a blank line before Markdown headings so Streamlit renders them cleanly.
    cleaned = re.sub(r"([^\n])\n(#{2,3}\s+)", r"\1\n\n\2", cleaned)
    return cleaned.strip()


def _format_batch_text(batch: list[DocumentUnit]) -> str:
    return "\n\n".join(f"[{unit.location}]\n{unit.text}" for unit in batch)


def _style_instructions(style: SummaryStyle) -> str:
    if style == "Short":
        return (
            "Write a concise **Short** summary with 5–7 clear bullet points total, "
            "grouped under clean `## ` headings."
        )
    return (
        "Write a **Detailed** section-by-section summary using `## ` main headings and "
        "`### ` subheadings with thorough bullet points."
    )


_MARKDOWN_FORMAT_RULES = (
    "Formatting requirements:\n"
    "- Use `## ` for main headings and `### ` for subheadings (reuse the document's own headings or slide titles when present).\n"
    "- Highlight key terms in **bold**.\n"
    "- Leave a blank line between sections and use `- ` bullet lists for points.\n"
    "- Output pure Markdown ONLY—do NOT include raw HTML tags.\n"
    "- Summarize ONLY from the text provided below; never invent facts.\n"
    "- Mention which pages, slides, or sections the points come from."
)


def _build_map_prompt(batch_text: str, part_num: int, total_parts: int) -> str:
    return (
        f"Summarize part {part_num} of {total_parts} of the user's document.\n"
        "Rules:\n"
        "- Extract the main ideas, key terms, and any section/slide titles using ONLY the text below.\n"
        "- Keep page/slide/section references (for example `Slide 4` or `Page 2`).\n"
        "- Output concise Markdown bullet points without raw HTML.\n\n"
        f"Document excerpt:\n{batch_text}"
    )


def _build_reduce_prompt(
    mini_summaries: list[str],
    source_file: str,
    scope_label: str,
    style: SummaryStyle,
) -> str:
    combined = "\n\n".join(
        f"--- Part {idx} ---\n{text}" for idx, text in enumerate(mini_summaries, start=1)
    )
    return (
        f"Combine these part summaries of '{source_file}' ({scope_label}) into one cohesive final summary.\n"
        f"{_style_instructions(style)}\n"
        f"{_MARKDOWN_FORMAT_RULES}\n\n"
        f"Part summaries:\n{combined}"
    )


def _build_single_pass_prompt(
    batch_text: str,
    source_file: str,
    scope_label: str,
    style: SummaryStyle,
) -> str:
    return (
        f"Summarize '{source_file}' ({scope_label}).\n"
        f"{_style_instructions(style)}\n"
        f"{_MARKDOWN_FORMAT_RULES}\n\n"
        f"Document text:\n{batch_text}"
    )


def _call_llm(llm: LLMClient, prompt: str, status_callback: StatusCallback | None) -> str:
    if status_callback is None:
        return llm.generate(prompt)
    try:
        return llm.generate(prompt, status_callback=status_callback)
    except TypeError:
        return llm.generate(prompt)


def summarize_document(
    units: list[DocumentUnit],
    llm_client: LLMClient,
    scope: SummaryScope = "whole",
    start_num: int | None = None,
    end_num: int | None = None,
    style: SummaryStyle = "Short",
    batch_char_limit: int = SUMMARY_BATCH_CHAR_LIMIT,
    max_map_calls: int = MAX_SUMMARY_MAP_CALLS,
    status_callback: StatusCallback | None = None,
) -> SummaryResult:
    """Summarize one document (or a validated range) via map-reduce."""
    selected_units, scope_label, total_units, noun = filter_units_by_scope(
        units,
        scope=scope,
        start_num=start_num,
        end_num=end_num,
    )
    source_file = selected_units[0].source_file

    batches = batch_units(selected_units, batch_char_limit=batch_char_limit)
    chosen_batches, was_sampled = sample_batches(batches, max_batches=max_map_calls)

    covered_units = [unit for batch in chosen_batches for unit in batch]
    covered_locations = list(dict.fromkeys(unit.location for unit in covered_units))

    if len(chosen_batches) == 1:
        if status_callback is not None:
            status_callback("Summarizing part 1 of 1...")
        raw_summary = _call_llm(
            llm_client,
            _build_single_pass_prompt(
                _format_batch_text(chosen_batches[0]),
                source_file=source_file,
                scope_label=scope_label,
                style=style,
            ),
            status_callback,
        )
    else:
        mini_summaries: list[str] = []
        total_parts = len(chosen_batches)
        for idx, batch in enumerate(chosen_batches, start=1):
            if status_callback is not None:
                status_callback(f"Summarizing part {idx} of {total_parts}...")
            mini = _call_llm(
                llm_client,
                _build_map_prompt(_format_batch_text(batch), idx, total_parts),
                status_callback,
            )
            mini_summaries.append(mini)

        if status_callback is not None:
            status_callback("Combining parts into final summary...")
        raw_summary = _call_llm(
            llm_client,
            _build_reduce_prompt(
                mini_summaries,
                source_file=source_file,
                scope_label=scope_label,
                style=style,
            ),
            status_callback,
        )

    sampling_note = (
        f"Summarized {len(chosen_batches)} of {len(batches)} parts, spread across the document."
        if was_sampled
        else None
    )

    return SummaryResult(
        source_file=source_file,
        scope_label=scope_label,
        style=style,
        markdown=sanitize_summary_markdown(raw_summary),
        covered_units_count=len(covered_units),
        total_units_count=total_units,
        unit_noun=noun,
        covered_locations=covered_locations,
        summarized_parts=len(chosen_batches),
        total_parts=len(batches),
        was_sampled=was_sampled,
        sampling_note=sampling_note,
    )
