"""Unit tests for document loaders and friendly error handling."""

import io

from docx import Document as DocxDocument
from pptx import Presentation
import pytest

from src.loaders import (
    DocumentLoadError,
    EmptyFileError,
    UnsupportedFileError,
    load_document,
    load_multiple_documents,
)


def _make_minimal_pdf(text: str) -> bytes:
    """Build a tiny valid single-page PDF containing `text` without extra libraries."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        ),
        (
            f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"\nendstream\nendobj\n"
        ),
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]

    buffer = io.BytesIO()
    buffer.write(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(buffer.tell())
        buffer.write(obj)

    xref_pos = buffer.tell()
    buffer.write(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    buffer.write(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        buffer.write(f"{offset:010d} 00000 n \n".encode("latin-1"))

    buffer.write(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("latin-1")
    )
    return buffer.getvalue()


def _make_sample_pptx() -> bytes:
    prs = Presentation()
    blank_layout = prs.slide_layouts[1]

    slide1 = prs.slides.add_slide(blank_layout)
    slide1.shapes.title.text = "RAG Overview"
    slide1.placeholders[1].text = "Open-book exam for LLMs."

    slide2 = prs.slides.add_slide(blank_layout)
    slide2.shapes.title.text = "Architecture"
    slide2.notes_slide.notes_text_frame.text = "Mention FAISS speed."

    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


def _make_sample_docx() -> bytes:
    doc = DocxDocument()
    doc.add_paragraph("Prefatory summary before any heading.")
    doc.add_heading("Architecture", level=1)
    doc.add_paragraph("We split documents into overlapping chunks.")
    doc.add_paragraph("FAISS retrieves the closest vectors.")

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_load_pdf_tracks_page_number() -> None:
    pdf_bytes = _make_minimal_pdf("Hello from PDF page one")
    units = load_document("sample.pdf", pdf_bytes)

    assert len(units) == 1
    assert "Hello from PDF page one" in units[0].text
    assert units[0].source_file == "sample.pdf"
    assert units[0].location == "Page 1"
    assert units[0].file_type == "pdf"


def test_load_pptx_tracks_slide_numbers_and_notes() -> None:
    pptx_bytes = _make_sample_pptx()
    units = load_document("slides.pptx", pptx_bytes)

    assert len(units) == 2
    assert units[0].location == "Slide 1"
    assert "RAG Overview" in units[0].text
    assert units[1].location == "Slide 2"
    assert "Speaker Notes: Mention FAISS speed." in units[1].text


def test_load_docx_tracks_sections_and_paragraphs() -> None:
    docx_bytes = _make_sample_docx()
    units = load_document("notes.docx", docx_bytes)

    locations = [u.location for u in units]
    assert locations == [
        "Paragraph 1",
        "Section 'Architecture' (Heading)",
        "Section 'Architecture', Paragraph 2",
        "Section 'Architecture', Paragraph 3",
    ]


def test_unsupported_file_raises_friendly_error() -> None:
    with pytest.raises(UnsupportedFileError, match="Supported formats"):
        load_document("notes.txt", b"hello")


def test_empty_bytes_raises_empty_file_error() -> None:
    with pytest.raises(EmptyFileError, match="0 bytes"):
        load_document("empty.pdf", b"")


def test_blank_docx_raises_empty_file_error() -> None:
    doc = DocxDocument()
    buf = io.BytesIO()
    doc.save(buf)

    with pytest.raises(EmptyFileError, match="No readable text"):
        load_document("blank.docx", buf.getvalue())


def test_corrupted_pdf_raises_document_load_error() -> None:
    with pytest.raises(DocumentLoadError, match="corrupted"):
        load_document("broken.pdf", b"not actually a pdf")


def test_load_multiple_documents_keeps_valid_and_reports_errors() -> None:
    files = [
        ("slides.pptx", _make_sample_pptx()),
        ("bad.csv", b"a,b,c"),
        ("empty.docx", b""),
    ]
    units, errors = load_multiple_documents(files)

    assert len(units) == 2
    assert all(u.source_file == "slides.pptx" for u in units)
    assert len(errors) == 2
