"""Document loaders for PDF (.pdf), PowerPoint (.pptx), and Word (.docx) files.

Each loader extracts readable text along with an exact human-readable source
location (page number, slide number, or Word section/paragraph) so answers can
always cite where a fact came from.
"""

from dataclasses import dataclass
import io
from pathlib import Path
from typing import Callable

from docx import Document as DocxDocument
from pptx import Presentation
from pypdf import PdfReader

from src.config import (
    GLUED_AVG_TOKEN_LENGTH,
    GLUED_LONG_TOKEN_LENGTH,
    GLUED_MIN_LONG_TOKENS,
    SUPPORTED_EXTENSIONS,
)


class DocumentLoadError(Exception):
    """Base exception for errors encountered while loading a document."""


class UnsupportedFileError(DocumentLoadError):
    """Raised when the uploaded file extension is not supported."""


class EmptyFileError(DocumentLoadError):
    """Raised when a file has 0 bytes or contains no extractable text."""


@dataclass(frozen=True)
class DocumentUnit:
    """A single extracted block of text paired with its origin metadata."""

    text: str
    source_file: str
    location: str
    file_type: str
    is_glued: bool = False


def _content_tokens(text: str) -> list[str]:
    """Return whitespace-separated tokens that contain letters or digits."""
    return [tok for tok in text.split() if any(ch.isalnum() for ch in tok)]


def _average_token_length(text: str) -> float:
    tokens = _content_tokens(text)
    if not tokens:
        return float("inf")
    return sum(len(tok) for tok in tokens) / len(tokens)


def is_text_glued(
    text: str,
    avg_token_threshold: float = GLUED_AVG_TOKEN_LENGTH,
    long_token_length: int = GLUED_LONG_TOKEN_LENGTH,
    min_long_tokens: int = GLUED_MIN_LONG_TOKENS,
) -> bool:
    """Return True if extracted text appears to be missing spaces between words."""
    tokens = _content_tokens(text)
    if not tokens:
        return False

    avg_len = sum(len(tok) for tok in tokens) / len(tokens)
    long_count = sum(1 for tok in tokens if len(tok) > long_token_length)
    return avg_len > avg_token_threshold or long_count >= min_long_tokens


def extract_pdf_page_with_fallback(page) -> tuple[str, bool]:
    """Extract text from a PDF page, retrying with layout mode if words look glued.

    Returns:
        `(extracted_text, still_glued)`.
    """
    default_text = (page.extract_text() or "").strip()
    if default_text and not is_text_glued(default_text):
        return default_text, False

    try:
        layout_text = (page.extract_text(extraction_mode="layout") or "").strip()
    except Exception:
        layout_text = ""

    if layout_text and not is_text_glued(layout_text):
        return layout_text, False

    candidates = [text for text in (default_text, layout_text) if text]
    if not candidates:
        return "", False

    best_text = min(candidates, key=_average_token_length)
    return best_text, is_text_glued(best_text)


def _extract_pdf(file_bytes: bytes, filename: str) -> list[DocumentUnit]:
    """Extract text page-by-page from a PDF file with a spacing fallback."""
    reader = PdfReader(io.BytesIO(file_bytes))
    units: list[DocumentUnit] = []

    for page_num, page in enumerate(reader.pages, start=1):
        text, still_glued = extract_pdf_page_with_fallback(page)
        if text:
            units.append(
                DocumentUnit(
                    text=text,
                    source_file=filename,
                    location=f"Page {page_num}",
                    file_type="pdf",
                    is_glued=still_glued,
                )
            )
    return units


def _extract_pptx(file_bytes: bytes, filename: str) -> list[DocumentUnit]:
    """Extract text slide-by-slide from a PowerPoint (.pptx) file."""
    presentation = Presentation(io.BytesIO(file_bytes))
    units: list[DocumentUnit] = []

    for slide_num, slide in enumerate(presentation.slides, start=1):
        parts: list[str] = []

        for shape in slide.shapes:
            if shape.has_text_frame:
                shape_text = "\n".join(
                    p.text.strip() for p in shape.text_frame.paragraphs if p.text.strip()
                )
                if shape_text:
                    parts.append(shape_text)

            if shape.has_table:
                for row in shape.table.rows:
                    row_text = " | ".join(
                        cell.text.strip() for cell in row.cells if cell.text.strip()
                    )
                    if row_text:
                        parts.append(row_text)

        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(f"Speaker Notes: {notes}")

        combined = "\n".join(parts).strip()
        if combined:
            units.append(
                DocumentUnit(
                    text=combined,
                    source_file=filename,
                    location=f"Slide {slide_num}",
                    file_type="pptx",
                )
            )
    return units


def _extract_docx(file_bytes: bytes, filename: str) -> list[DocumentUnit]:
    """Extract paragraphs and tables from a Word (.docx) file with section labels."""
    doc = DocxDocument(io.BytesIO(file_bytes))
    units: list[DocumentUnit] = []
    current_section: str | None = None
    para_num = 0

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue

        style_name = para.style.name if para.style else ""
        if style_name.startswith("Heading"):
            current_section = text
            location = f"Section '{current_section}' (Heading)"
        else:
            para_num += 1
            if current_section:
                location = f"Section '{current_section}', Paragraph {para_num}"
            else:
                location = f"Paragraph {para_num}"

        units.append(
            DocumentUnit(
                text=text,
                source_file=filename,
                location=location,
                file_type="docx",
            )
        )

    for table_num, table in enumerate(doc.tables, start=1):
        rows_text: list[str] = []
        for row in table.rows:
            row_text = " | ".join(
                cell.text.strip() for cell in row.cells if cell.text.strip()
            )
            if row_text:
                rows_text.append(row_text)

        if rows_text:
            units.append(
                DocumentUnit(
                    text="\n".join(rows_text),
                    source_file=filename,
                    location=f"Table {table_num}",
                    file_type="docx",
                )
            )

    return units


_EXTRACTORS: dict[str, Callable[[bytes, str], list[DocumentUnit]]] = {
    ".pdf": _extract_pdf,
    ".pptx": _extract_pptx,
    ".docx": _extract_docx,
}


def load_document(filename: str, file_bytes: bytes) -> list[DocumentUnit]:
    """Validate and extract text units from a single uploaded document.

    Raises:
        UnsupportedFileError: If the extension is not .pdf, .pptx, or .docx.
        EmptyFileError: If the file is 0 bytes or has no extractable text.
        DocumentLoadError: If the file cannot be parsed (e.g., corrupted).
    """
    ext = Path(filename).suffix.lower()
    extractor = _EXTRACTORS.get(ext)
    if extractor is None:
        supported = ", ".join(SUPPORTED_EXTENSIONS)
        raise UnsupportedFileError(
            f"Unsupported file type '{ext or 'none'}' for '{filename}'. "
            f"Supported formats: {supported}."
        )

    if not file_bytes:
        raise EmptyFileError(f"'{filename}' is empty (0 bytes).")

    try:
        units = extractor(file_bytes, filename)
    except DocumentLoadError:
        raise
    except Exception as exc:
        raise DocumentLoadError(
            f"Could not read '{filename}'. The file may be corrupted or encrypted."
        ) from exc

    if not units:
        raise EmptyFileError(
            f"No readable text found in '{filename}'. "
            "Note: scanned image-only PDFs are not supported."
        )

    return units


def load_multiple_documents(
    files: list[tuple[str, bytes]],
) -> tuple[list[DocumentUnit], list[str]]:
    """Load multiple (filename, file_bytes) pairs without failing the whole batch.

    Returns:
        A tuple of (extracted_units, error_messages).
    """
    all_units: list[DocumentUnit] = []
    errors: list[str] = []

    for filename, file_bytes in files:
        try:
            all_units.extend(load_document(filename, file_bytes))
        except DocumentLoadError as exc:
            errors.append(str(exc))

    return all_units, errors
