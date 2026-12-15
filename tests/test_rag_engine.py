"""Unit tests for the two-layer RAG relevance gate, evidence extraction, and errors.

All tests use a fake LLM client and fake embedder—no real Gemini API calls are made.
"""

import json
import numpy as np
import pytest

from src.chunker import TextChunk
from src.rag_engine import (
    FALLBACK_LABEL,
    FROM_DOCS_LABEL,
    GeminiApiError,
    GeminiClient,
    MissingApiKeyError,
    RagEngine,
    RateLimitError,
    RequestTimeoutError,
    _classify_api_error,
    load_gemini_api_key,
    redact_secrets,
)
from src.vector_store import VectorStore


class FakeEmbedder:
    """Deterministic keyword embedder for offline RAG engine tests."""

    VOCAB = ("faiss", "vector", "rag", "gemini", "python", "pizza")

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            lowered = text.lower()
            rows.append([float(lowered.count(word)) for word in self.VOCAB])
        return np.asarray(rows, dtype=np.float32)


class FakeGeminiClient:
    """Scripted fake LLM client that records prompts and returns canned replies."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if not self._responses:
            raise AssertionError("FakeGeminiClient ran out of scripted responses.")
        return self._responses.pop(0)


def _build_test_store() -> VectorStore:
    store = VectorStore(embedder=FakeEmbedder())
    store.build_index(
        [
            TextChunk(
                text=(
                    "FAISS stores normalized vectors for fast similarity search. "
                    "It runs completely locally in Python."
                ),
                source_file="architecture.pdf",
                location="Page 2",
                file_type="pdf",
                chunk_id=0,
            ),
            TextChunk(
                text="RAG uses Gemini only after retrieving relevant chunks.",
                source_file="slides.pptx",
                location="Slide 4",
                file_type="pptx",
                chunk_id=1,
            ),
        ]
    )
    return store


def test_layer1_low_similarity_triggers_gemini_fallback_directly() -> None:
    store = _build_test_store()
    fake_llm = FakeGeminiClient(["Paris is the capital of France."])
    engine = RagEngine(vector_store=store, llm_client=fake_llm, relevance_threshold=0.35)

    response = engine.answer_question("What is the capital of France?")

    assert response.from_documents is False
    assert response.label == FALLBACK_LABEL
    assert response.answer == "Paris is the capital of France."
    assert response.sources == []
    assert response.evidence == []
    assert response.top_score == pytest.approx(0.0)
    # Layer 1 rejected immediately, so LLM was called only once (for fallback).
    assert len(fake_llm.prompts) == 1


def test_layer2_abstention_switches_to_gemini_fallback() -> None:
    store = _build_test_store()
    # Shares keyword "Python" so Layer 1 passes, but docs don't answer GIL question.
    layer2_not_found = json.dumps({"found": False, "answer": "", "evidence": []})
    fake_llm = FakeGeminiClient(
        [layer2_not_found, "The GIL is Python's Global Interpreter Lock."]
    )
    engine = RagEngine(vector_store=store, llm_client=fake_llm, relevance_threshold=0.35)

    response = engine.answer_question("How does Python's GIL work?")

    assert response.from_documents is False
    assert response.label == FALLBACK_LABEL
    assert "Global Interpreter Lock" in response.answer
    assert response.sources == []
    assert response.evidence == []
    assert len(fake_llm.prompts) == 2


def test_grounded_answer_returns_sources_and_verified_evidence_sentences() -> None:
    store = _build_test_store()
    grounded_json = (
        "```json\n"
        + json.dumps(
            {
                "found": True,
                "answer": "FAISS stores normalized vectors locally in Python for fast search.",
                "evidence": [
                    {
                        "excerpt_number": 1,
                        "quote": "FAISS stores normalized vectors for fast similarity search.",
                    },
                    {
                        "excerpt_number": 1,
                        "quote": "This hallucinated sentence is not in the chunk.",
                    },
                ],
            }
        )
        + "\n```"
    )
    fake_llm = FakeGeminiClient([grounded_json])
    engine = RagEngine(vector_store=store, llm_client=fake_llm, relevance_threshold=0.35)

    response = engine.answer_question("How does FAISS work in Python?")

    assert response.from_documents is True
    assert response.label == FROM_DOCS_LABEL
    assert len(response.sources) == 1
    assert response.sources[0].source_file == "architecture.pdf"
    assert response.sources[0].location == "Page 2"
    # Only the real verbatim sentence from the chunk is kept as evidence.
    assert len(response.evidence) == 1
    assert response.evidence[0].sentence == "FAISS stores normalized vectors for fast similarity search."
    assert response.evidence[0].chunk_id == 0
    assert response.evidence[0].source_file == "architecture.pdf"


def test_empty_question_raises_value_error() -> None:
    store = _build_test_store()
    engine = RagEngine(vector_store=store, llm_client=FakeGeminiClient([]))

    with pytest.raises(ValueError, match="non-empty"):
        engine.answer_question("   ")


def test_load_api_key_rejects_missing_or_placeholder_without_leaking(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    # Point to an empty temp .env path so any real project .env is ignored.
    missing_env = tmp_path / ".env"
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(MissingApiKeyError, match="GEMINI_API_KEY is missing"):
        load_gemini_api_key(dotenv_path=missing_env)

    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    with pytest.raises(MissingApiKeyError, match="GEMINI_API_KEY is missing"):
        load_gemini_api_key(dotenv_path=missing_env)

    fake_secret = "AIzaFakeSecretKey12345"
    monkeypatch.setenv("GEMINI_API_KEY", fake_secret)
    assert load_gemini_api_key(dotenv_path=missing_env) == fake_secret


def test_rate_limit_and_auth_errors_never_leak_secret_key() -> None:
    secret = "AIzaFakeSecretKey99999"
    rate_err = _classify_api_error(RuntimeError(f"429 RESOURCE_EXHAUSTED for key={secret}"))
    assert isinstance(rate_err, RateLimitError)
    assert secret not in str(rate_err)

    auth_err = _classify_api_error(RuntimeError(f"403 API key invalid: {secret}"))
    assert isinstance(auth_err, GeminiApiError)
    assert secret not in str(auth_err)


def test_gemini_client_handles_empty_sdk_response_safely() -> None:
    class EmptyResponseModels:
        def generate_content(self, model: str, contents: str):
            return type("Resp", (), {"text": "   "})()

    client = GeminiClient(api_key="dummy-test-key")
    client._client = type("FakeSdk", (), {"models": EmptyResponseModels()})()

    with pytest.raises(GeminiApiError, match="empty response"):
        client.generate("hello")


def test_gemini_client_handles_timeout_and_configures_20s_timeout() -> None:
    class TimedOutModels:
        def generate_content(self, model: str, contents: str):
            raise TimeoutError("Request timed out while contacting key=AIzaFakeSecretKey77777")

    client = GeminiClient(api_key="dummy-test-key")
    assert client.timeout_seconds == 20
    assert client._get_client()._api_client._http_options.timeout == 20_000

    client._client = type("FakeSdk", (), {"models": TimedOutModels()})()
    with pytest.raises(RequestTimeoutError, match="timed out") as exc_info:
        client.generate("hello")

    assert "AIzaFakeSecretKey77777" not in str(exc_info.value)
    assert redact_secrets("failed for key=AIzaFakeSecretKey77777") == "failed for key=[REDACTED_KEY]"
