"""Unit tests for Streamlit UI helpers (upload limits, highlighting, indexing)."""

import io

from docx import Document as DocxDocument
import numpy as np
import pytest

from src.chunker import TextChunk
from src.rag_engine import (
    FALLBACK_LABEL,
    FROM_DOCS_LABEL,
    EvidenceItem,
    MissingApiKeyError,
    RagResponse,
    SourceCitation,
)
from src.ui_helpers import (
    build_source_previews,
    has_env_api_key,
    highlight_evidence_html,
    index_uploaded_files,
    resolve_session_api_key,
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
