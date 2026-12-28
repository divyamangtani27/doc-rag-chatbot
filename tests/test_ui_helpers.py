"""Unit tests for Streamlit UI helpers (upload limits, highlighting, indexing)."""

import io

from docx import Document as DocxDocument
import numpy as np
import pytest

from src.chunker import TextChunk
from src.rag_engine import (
    FALLBACK_LABEL,
    FROM_DOCS_LABEL,
    SUMMARY_LABEL,
    EvidenceItem,
    MissingApiKeyError,
    RagResponse,
    SourceCitation,
)
from src.ui_helpers import (
    build_citation_items,
    build_source_previews,
    find_cached_entry_for_file,
    format_not_found_detail,
    format_single_file_chip_html,
    format_source_attribution,
    format_source_chips_html,
    has_env_api_key,
    highlight_evidence_html,
    index_uploaded_bundle,
    index_uploaded_files,
    is_summary_request,
    make_summary_cache_key,
    resolve_session_api_key,
    split_citation_chips,
    validate_upload_batch,
)
from src.vector_store import SearchResult


class FakeUpload:
    """Mimics Streamlit's UploadedFile object."""

    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


class FakeEmbedder:
    VOCAB = ("rag", "faiss", "streamlit")

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            lowered = text.lower()
            rows.append([float(lowered.count(w)) for w in self.VOCAB])
        return np.asarray(rows, dtype=np.float32)


def _make_docx_bytes(text: str) -> bytes:
    doc = DocxDocument()
    doc.add_paragraph(text)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_validate_upload_batch_enforces_max_3_files() -> None:
    four_files = [FakeUpload(f"doc{i}.pdf", b"data") for i in range(4)]
    pairs, error = validate_upload_batch(four_files, max_files=3)

    assert pairs == []
    assert error is not None
    assert "maximum is 3 files" in error

    three_files = four_files[:3]
    pairs, error = validate_upload_batch(three_files, max_files=3)
    assert error is None
    assert len(pairs) == 3


def test_highlight_evidence_html_marks_sentences_and_escapes_html() -> None:
    chunk_text = "First line <script>alert(1)</script>. FAISS searches vectors fast."
    rendered = highlight_evidence_html(chunk_text, ["FAISS searches vectors fast."])

    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "<script>" not in rendered
    assert "<mark" in rendered
    assert "FAISS searches vectors fast.</mark>" in rendered


def test_build_source_previews_empty_for_gemini_fallback() -> None:
    fallback_response = RagResponse(
        answer="General answer.",
        from_documents=False,
        label=FALLBACK_LABEL,
        sources=[],
        evidence=[],
        top_score=0.1,
        retrieved_chunks=[],
    )
    assert build_source_previews(fallback_response) == []


def test_build_source_previews_attaches_evidence_to_matching_chunk() -> None:
    chunk = TextChunk("RAG uses FAISS. It cites sources.", "notes.docx", "Paragraph 1", "docx", 0)
    grounded_response = RagResponse(
        answer="RAG uses FAISS.",
        from_documents=True,
        label=FROM_DOCS_LABEL,
        sources=[SourceCitation("notes.docx", "Paragraph 1", 0.9, chunk.text)],
        evidence=[EvidenceItem("RAG uses FAISS.", "notes.docx", "Paragraph 1", 0)],
        top_score=0.9,
        retrieved_chunks=[SearchResult(chunk=chunk, score=0.9)],
    )

    previews = build_source_previews(grounded_response)
    assert len(previews) == 1
    assert previews[0].evidence_sentences == ["RAG uses FAISS."]


def test_index_uploaded_files_indexes_valid_and_reports_bad_files() -> None:
    valid_docx = _make_docx_bytes("RAG uses Streamlit and FAISS.")
    store, indexed_files, errors, chunk_count = index_uploaded_files(
        [("valid.docx", valid_docx), ("bad.txt", b"not supported")],
        embedder=FakeEmbedder(),
    )

    assert store is not None
    assert indexed_files == ["valid.docx"]
    assert chunk_count >= 1
    assert len(errors) == 1


def test_resolve_session_api_key_prefers_sidebar_then_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    missing_env = tmp_path / ".env"
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    assert has_env_api_key(dotenv_path=missing_env) is False
    assert resolve_session_api_key("  session-key  ", dotenv_path=missing_env) == "session-key"

    with pytest.raises(MissingApiKeyError):
        resolve_session_api_key("", dotenv_path=missing_env)

    monkeypatch.setenv("GEMINI_API_KEY", "env-key")
    assert has_env_api_key(dotenv_path=missing_env) is True
    assert resolve_session_api_key("", dotenv_path=missing_env) == "env-key"


def test_is_summary_request_detects_summary_prompts() -> None:
    assert is_summary_request("summarize this document") is True
    assert is_summary_request("Tell me the key takeaways from the PPT") is True
    assert is_summary_request("What is this about?") is True
    assert is_summary_request("What is a Martian sol?") is False


def test_format_not_found_detail_shows_closest_match_and_threshold() -> None:
    low_score = RagResponse(
        answer="General answer.",
        from_documents=False,
        label=FALLBACK_LABEL,
        sources=[],
        evidence=[],
        top_score=0.21,
        retrieved_chunks=[],
        relevance_threshold=0.35,
    )
    msg = format_not_found_detail(low_score)
    assert "Closest match 0.21, needed 0.35" in msg

    abstained = RagResponse(
        answer="General answer.",
        from_documents=False,
        label=FALLBACK_LABEL,
        sources=[],
        evidence=[],
        top_score=0.44,
        retrieved_chunks=[],
        relevance_threshold=0.35,
    )
    assert "did not answer the question" in format_not_found_detail(abstained)


def test_build_source_previews_empty_for_summary_response() -> None:
    summary_response = RagResponse(
        answer="Summary text.",
        from_documents=True,
        label=SUMMARY_LABEL,
        sources=[SourceCitation("deck.pptx", "Slide 1", 1.0, "Slide 1 text.")],
        evidence=[],
        top_score=1.0,
        retrieved_chunks=[],
    )
    assert build_source_previews(summary_response) == []


def test_format_source_attribution_and_chips_html() -> None:
    grounded = RagResponse(
        answer="Mars is red.",
        from_documents=True,
        label=FROM_DOCS_LABEL,
        sources=[
            SourceCitation("mars.pdf", "Page 1", 0.85, "Mars is red."),
            SourceCitation("mars.pdf", "Page 1", 0.80, "Duplicate location."),
            SourceCitation("notes.docx", "Section 'Color'", 0.72, "Iron oxide."),
        ],
        evidence=[],
        top_score=0.85,
        retrieved_chunks=[],
    )
    line, chips = format_source_attribution(grounded)
    assert chips == ["mars.pdf (Page 1)", "notes.docx (Section 'Color')"]
    assert line == "Found in: mars.pdf (Page 1), notes.docx (Section 'Color')"
    chips_html = format_source_chips_html(chips)
    assert "mars.pdf (Page 1)" in chips_html

    fallback = RagResponse(
        answer="General answer.",
        from_documents=False,
        label=FALLBACK_LABEL,
        sources=[],
        evidence=[],
        top_score=0.1,
        retrieved_chunks=[],
    )
    fb_line, fb_chips = format_source_attribution(fallback)
    assert fb_line == "Not found in any uploaded document"
    assert fb_chips == []


def test_index_uploaded_files_reports_progress_stages() -> None:
    valid_docx = _make_docx_bytes("RAG uses Streamlit and FAISS.")
    stages: list[tuple[float, str]] = []

    store, indexed_files, errors, chunk_count = index_uploaded_files(
        [("doc1.docx", valid_docx)],
        embedder=FakeEmbedder(),
        progress_callback=lambda pct, msg: stages.append((pct, msg)),
    )

    assert store is not None
    assert indexed_files == ["doc1.docx"]
    assert errors == []
    assert chunk_count >= 1
    assert any("Reading file 1 of 1" in msg for _, msg in stages)
    assert any("Splitting into chunks" in msg for _, msg in stages)
    assert any("Building search index" in msg for _, msg in stages)
    assert stages[-1][0] == pytest.approx(1.0)
    assert "Ready: 1 document(s)" in stages[-1][1]


def test_index_uploaded_bundle_and_cache_key_helpers() -> None:
    docx_bytes = _make_docx_bytes("Summary and mind map content.")
    bundle = index_uploaded_bundle([("notes.docx", docx_bytes)], embedder=FakeEmbedder())

    assert bundle.vector_store is not None
    assert "notes.docx" in bundle.units_by_file
    assert len(bundle.units_by_file["notes.docx"]) == 1

    whole_key = make_summary_cache_key("notes.docx", "whole", 1, 5, "Short")
    range_key = make_summary_cache_key("notes.docx", "range", 1, 3, "Detailed")
    assert whole_key == ("notes.docx", "whole", None, None, "Short")
    assert range_key == ("notes.docx", "range", 1, 3, "Detailed")

    cache = {range_key: "range_val", whole_key: "whole_val"}
    found = find_cached_entry_for_file(cache, "notes.docx")
    assert found == (whole_key, "whole_val")
    assert "notes.docx" in format_single_file_chip_html("notes.docx")


def test_build_citation_items_deduplicates_and_attaches_evidence() -> None:
    chunk_a = TextChunk("Mars is red. Iron oxide causes it.", "mars.pdf", "Page 1", "pdf", 0)
    chunk_b = TextChunk("Voyager launched in 1977.", "voyager.pptx", "Slide 1", "pptx", 1)
    response = RagResponse(
        answer="Mars is red and Voyager launched in 1977.",
        from_documents=True,
        label=FROM_DOCS_LABEL,
        sources=[
            SourceCitation("mars.pdf", "Page 1", 0.90, chunk_a.text),
            SourceCitation("mars.pdf", "Page 1", 0.80, "Duplicate"),
            SourceCitation("voyager.pptx", "Slide 1", 0.75, chunk_b.text),
        ],
        evidence=[
            EvidenceItem("Mars is red.", "mars.pdf", "Page 1", 0),
            EvidenceItem("Mars is red.", "mars.pdf", "Page 1", 0),
        ],
        top_score=0.90,
        retrieved_chunks=[
            SearchResult(chunk=chunk_a, score=0.90),
            SearchResult(chunk=chunk_b, score=0.75),
        ],
    )

    citations = build_citation_items(response)
    assert [c.label for c in citations] == ["mars.pdf · Page 1", "voyager.pptx · Slide 1"]
    assert citations[0].evidence_sentences == ["Mars is red."]
    assert citations[0].chunk_text == chunk_a.text
    assert citations[1].evidence_sentences == []

    fallback = RagResponse(
        answer="General.",
        from_documents=False,
        label=FALLBACK_LABEL,
        sources=[],
        evidence=[],
        top_score=0.1,
        retrieved_chunks=[],
    )
    assert build_citation_items(fallback) == []


def test_split_citation_chips_caps_visible_at_five() -> None:
    response = RagResponse(
        answer="Summary.",
        from_documents=True,
        label=SUMMARY_LABEL,
        sources=[
            SourceCitation("deck.pptx", f"Slide {i}", 1.0, f"Slide {i} text.")
            for i in range(1, 8)
        ],
        evidence=[],
        top_score=1.0,
        retrieved_chunks=[],
    )
    citations = build_citation_items(response)
    visible, overflow = split_citation_chips(citations)

    assert len(visible) == 5
    assert len(overflow) == 2
    assert overflow[0].location == "Slide 6"
