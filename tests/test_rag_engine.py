"""Unit tests for the RAG relevance gate, evidence extraction, and Gemini reliability.

All tests use fake LLM and embedder clients—no real Gemini API calls are made.
"""

import json

import numpy as np
import pytest

from src.chunker import TextChunk
from src.rag_engine import (
    FALLBACK_LABEL,
    FROM_DOCS_LABEL,
    SUMMARY_LABEL,
    GeminiApiError,
    GeminiClient,
    MissingApiKeyError,
    RagEngine,
    RateLimitError,
    RequestTimeoutError,
    ServerError,
    _classify_api_error,
    is_summary_request,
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

    def generate(self, prompt: str, status_callback=None) -> str:
        self.prompts.append(prompt)
        if not self._responses:
            raise AssertionError("FakeGeminiClient ran out of scripted responses.")
        return self._responses.pop(0)


class FakeHttpError(Exception):
    """Mimics google-genai APIError carrying an HTTP status code."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(f"{code} {message}")
        self.code = code


class ScriptedModels:
    """Fake SDK `models` namespace supporting model-level success/error scripts."""

    def __init__(self, outcomes: list[object]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict] = []

    def generate_content(self, model: str, contents: str, config=None):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if not self._outcomes:
            raise AssertionError("ScriptedModels ran out of outcomes.")
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return type("Resp", (), {"text": outcome})()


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
    assert len(fake_llm.prompts) == 1


def test_layer2_abstention_switches_to_gemini_fallback() -> None:
    store = _build_test_store()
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


def test_malformed_json_from_lite_model_falls_back_gracefully() -> None:
    store = _build_test_store()
    fake_llm = FakeGeminiClient(
        [
            "Sure! Here is what I found: {not valid json at all",
            "Fallback answer from Gemini.",
        ]
    )
    engine = RagEngine(vector_store=store, llm_client=fake_llm, relevance_threshold=0.35)

    response = engine.answer_question("How does FAISS work in Python?")

    assert response.from_documents is False
    assert response.label == FALLBACK_LABEL
    assert response.answer == "Fallback answer from Gemini."
    assert response.sources == []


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
    assert len(response.evidence) == 1
    assert response.evidence[0].sentence == "FAISS stores normalized vectors for fast similarity search."
    assert response.evidence[0].chunk_id == 0


def test_empty_question_raises_value_error() -> None:
    store = _build_test_store()
    engine = RagEngine(vector_store=store, llm_client=FakeGeminiClient([]))

    with pytest.raises(ValueError, match="non-empty"):
        engine.answer_question("   ")


def test_load_api_key_rejects_missing_or_placeholder_without_leaking(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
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


def test_rate_limit_and_auth_errors_include_status_and_never_leak_key() -> None:
    secret = "AIzaFakeSecretKey99999"
    rate_err = _classify_api_error(RuntimeError(f"429 RESOURCE_EXHAUSTED for key={secret}"))
    assert isinstance(rate_err, RateLimitError)
    assert rate_err.status_code == 429
    assert "429" in str(rate_err)
    assert secret not in str(rate_err)

    auth_err = _classify_api_error(RuntimeError(f"403 API key invalid: {secret}"))
    assert isinstance(auth_err, GeminiApiError)
    assert auth_err.status_code == 403
    assert "403" in str(auth_err)
    assert secret not in str(auth_err)


def test_gemini_client_configures_40s_timeout_and_low_thinking_level() -> None:
    client = GeminiClient(api_key="dummy-test-key")
    assert client.model_name == "gemini-3.5-flash-lite"
    assert client.fallback_model == "gemini-3.8-flash"
    assert client.timeout_seconds == 40
    assert client.total_wait_seconds == 90
    assert client._get_client()._api_client._http_options.timeout == 40_000

    gen_config = client._build_generate_config()
    assert str(gen_config.thinking_config.thinking_level).endswith("LOW")


def test_gemini_client_main_fails_once_then_retry_succeeds() -> None:
    models = ScriptedModels(
        [
            FakeHttpError(503, "UNAVAILABLE"),
            "Recovered on retry!",
        ]
    )
    client = GeminiClient(
        api_key="dummy-test-key",
        sdk_client=type("FakeSdk", (), {"models": models})(),
    )

    statuses: list[str] = []
    result = client.generate("hello", status_callback=statuses.append)

    assert result == "Recovered on retry!"
    assert [c["model"] for c in models.calls] == [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
    ]
    assert len(statuses) == 1
    assert "retrying once" in statuses[0]


def test_gemini_client_main_fails_twice_then_fallback_model_works() -> None:
    models = ScriptedModels(
        [
            FakeHttpError(503, "UNAVAILABLE"),
            TimeoutError("DEADLINE_EXCEEDED"),
            "Answer from fallback model!",
        ]
    )
    client = GeminiClient(
        api_key="dummy-test-key",
        sdk_client=type("FakeSdk", (), {"models": models})(),
    )

    statuses: list[str] = []
    result = client.generate("hello", status_callback=statuses.append)

    assert result == "Answer from fallback model!"
    assert [c["model"] for c in models.calls] == [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
    ]
    assert len(statuses) == 2
    assert "gemini-3.8-flash" in statuses[1]


def test_gemini_client_both_main_and_fallback_fail_includes_http_status() -> None:
    models = ScriptedModels(
        [
            FakeHttpError(503, "UNAVAILABLE"),
            FakeHttpError(503, "UNAVAILABLE"),
            FakeHttpError(502, "BAD_GATEWAY key=AIzaFakeSecretKey00000"),
        ]
    )
    client = GeminiClient(
        api_key="dummy-test-key",
        sdk_client=type("FakeSdk", (), {"models": models})(),
    )

    with pytest.raises(ServerError, match="HTTP 502") as exc_info:
        client.generate("hello")

    assert exc_info.value.status_code == 502
    assert "AIzaFakeSecretKey00000" not in str(exc_info.value)


def test_gemini_client_timeout_and_total_wait_cap() -> None:
    # Simulate clock advancing past the 90s cap after the first timeout.
    ticks = iter([0.0, 0.0, 95.0])
    models = ScriptedModels(
        [
            TimeoutError("Request timed out while contacting key=AIzaFakeSecretKey77777"),
        ]
    )
    client = GeminiClient(
        api_key="dummy-test-key",
        time_fn=lambda: next(ticks),
        sdk_client=type("FakeSdk", (), {"models": models})(),
    )

    with pytest.raises(RequestTimeoutError, match="timed out") as exc_info:
        client.generate("hello")

    # Stopped after attempt 1 because elapsed (95s) exceeded total_wait_seconds (90s).
    assert len(models.calls) == 1
    assert "AIzaFakeSecretKey77777" not in str(exc_info.value)
    assert redact_secrets("failed for key=AIzaFakeSecretKey77777") == "failed for key=[REDACTED_KEY]"


def test_rag_engine_emits_multistage_status_updates() -> None:
    store = _build_test_store()
    fake_llm = FakeGeminiClient(["Paris is the capital of France."])
    engine = RagEngine(vector_store=store, llm_client=fake_llm, relevance_threshold=0.35)

    stages: list[str] = []
    engine.answer_question("What is the capital of France?", status_callback=stages.append)

    assert stages == [
        "Searching your documents...",
        "Checking relevance...",
        "Asking Gemini...",
        "Writing the answer...",
    ]


@pytest.mark.parametrize(
    "prompt",
    [
        "Summarize this file",
        "Give me a summary",
        "Tell me the key takeaways from the PPT",
        "What are the main points?",
        "List the key points",
        "Give an overview of the deck",
        "What is the gist here?",
        "What is this about?",
        "What is the presentation about?",
        "Explain the PPT please",
        "Explain this PDF",
        "Explain the document",
    ],
)
def test_is_summary_request_matches_overview_phrases(prompt: str) -> None:
    assert is_summary_request(prompt) is True


@pytest.mark.parametrize(
    "prompt",
    [
        "How long is a day on Mars?",
        "What is the capital of France?",
        "Explain how photosynthesis works",
    ],
)
def test_is_summary_request_ignores_regular_questions(prompt: str) -> None:
    assert is_summary_request(prompt) is False


def test_summary_intent_uses_whole_document_path_capped_at_30() -> None:
    # Build 35 slides with 2 chunks each (70 chunks total).
    chunks = []
    cid = 0
    for slide in range(1, 36):
        chunks.append(TextChunk(f"Slide {slide} intro point.", "deck.pptx", f"Slide {slide}", "pptx", cid))
        cid += 1
        chunks.append(TextChunk(f"Slide {slide} extra detail.", "deck.pptx", f"Slide {slide}", "pptx", cid))
        cid += 1

    store = VectorStore(embedder=FakeEmbedder())
    store.build_index(chunks)

    fake_llm = FakeGeminiClient(["- Key takeaway 1 from Slide 1\n- Key takeaway 2 from Slide 35"])
    engine = RagEngine(vector_store=store, llm_client=fake_llm, relevance_threshold=0.35)

    response = engine.answer_question("Tell me the key takeaways from the PPT")

    assert response.from_documents is True
    assert response.label == SUMMARY_LABEL
    assert len(fake_llm.prompts) == 1
    sent_prompt = fake_llm.prompts[0]
    assert "Summarize ONLY from the document excerpts provided below" in sent_prompt
    assert len(response.retrieved_chunks) == 30
    assert len(response.sources) == 30
    assert response.sources[0].location == "Slide 1"
    assert response.sources[-1].location == "Slide 34"


def test_fallback_prompt_tells_gemini_documents_were_uploaded() -> None:
    store = _build_test_store()
    fake_llm = FakeGeminiClient(["Paris is the capital of France."])
    engine = RagEngine(vector_store=store, llm_client=fake_llm, relevance_threshold=0.35)

    engine.answer_question("What is the capital of France?")

    assert len(fake_llm.prompts) == 1
    prompt_sent = fake_llm.prompts[0]
    assert "HAS already uploaded document(s)" in prompt_sent
    assert "architecture.pdf" in prompt_sent
    assert "slides.pptx" in prompt_sent
    assert "NEVER say the user forgot to attach or upload a file" in prompt_sent
