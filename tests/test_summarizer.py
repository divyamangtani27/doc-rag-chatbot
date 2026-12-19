"""Unit tests for map-reduce summarization, range validation, and Markdown safety."""

import pytest

from src.loaders import DocumentUnit
from src.rag_engine import GeminiClient
from src.summarizer import (
    SummaryRangeError,
    batch_units,
    filter_units_by_scope,
    sample_batches,
    sanitize_summary_markdown,
    summarize_document,
)


class FakeLLMClient:
    """Scripted fake LLM recording prompts and returning deterministic replies."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []

    def generate(self, prompt: str, status_callback=None) -> str:
        self.prompts.append(prompt)
        if not self._responses:
            raise AssertionError("FakeLLMClient ran out of scripted responses.")
        return self._responses.pop(0)


def _make_slide_units(count: int, text_size: int = 40) -> list[DocumentUnit]:
    return [
        DocumentUnit(
            text=f"Slide {i} content " + ("x" * text_size),
            source_file="deck.pptx",
            location=f"Slide {i}",
            file_type="pptx",
        )
        for i in range(1, count + 1)
    ]


def test_range_validation_errors() -> None:
    units = _make_slide_units(5)

    with pytest.raises(SummaryRangeError, match="empty|No readable"):
        filter_units_by_scope([], scope="whole")

    with pytest.raises(SummaryRangeError, match="cannot be greater than end"):
        filter_units_by_scope(units, scope="range", start_num=5, end_num=2)

    with pytest.raises(SummaryRangeError, match="outside the document"):
        filter_units_by_scope(units, scope="range", start_num=1, end_num=10)


def test_range_filtering_keeps_requested_slides() -> None:
    units = _make_slide_units(5)
    selected, label, total, noun = filter_units_by_scope(
        units, scope="range", start_num=2, end_num=4
    )

    assert [u.location for u in selected] == ["Slide 2", "Slide 3", "Slide 4"]
    assert label == "Slides 2–4"
    assert total == 5
    assert noun == "slides"


def test_batching_and_sampling_over_cap() -> None:
    # 12 slides of ~110 chars each with batch limit 150 -> 12 batches > cap 8.
    units = _make_slide_units(12, text_size=100)
    batches = batch_units(units, batch_char_limit=150)
    assert len(batches) == 12

    sampled, was_sampled = sample_batches(batches, max_batches=8)
    assert was_sampled is True
    assert len(sampled) == 8
    # Spread across document: includes start and near-end.
    assert sampled[0][0].location == "Slide 1"
    assert sampled[-1][0].location == "Slide 11"


def test_map_reduce_flow_styles_and_progress() -> None:
    units = _make_slide_units(12, text_size=100)
    # 8 map calls + 1 reduce call = 9 responses
    responses = [f"- Mini summary {i}" for i in range(1, 9)] + [
        "## Overview\n### Key Points\n- **RAG** retrieves facts (Slide 1)."
    ]
    fake_llm = FakeLLMClient(responses)
    statuses: list[str] = []

    result = summarize_document(
        units,
        llm_client=fake_llm,
        scope="whole",
        style="Detailed",
        batch_char_limit=150,
        max_map_calls=8,
        status_callback=statuses.append,
    )

    assert len(fake_llm.prompts) == 9
    assert "Detailed" in fake_llm.prompts[-1]
    assert result.was_sampled is True
    assert result.sampling_note == "Summarized 8 of 12 parts, spread across the document."
    assert result.covered_units_count == 8
    assert result.total_units_count == 12
    assert "Summarizing part 1 of 8..." in statuses
    assert "Summarizing part 8 of 8..." in statuses
    assert "Combining parts into final summary..." in statuses


def test_single_batch_short_style_skips_redundant_reduce_call() -> None:
    units = _make_slide_units(2, text_size=20)
    fake_llm = FakeLLMClient(["## Summary\n- **Point one** from Slide 1."])
    statuses: list[str] = []

    result = summarize_document(
        units,
        llm_client=fake_llm,
        scope="whole",
        style="Short",
        batch_char_limit=6000,
        status_callback=statuses.append,
    )

    assert len(fake_llm.prompts) == 1
    assert "5–7 clear bullet points" in fake_llm.prompts[0]
    assert result.was_sampled is False
    assert result.sampling_note is None
    assert statuses == ["Summarizing part 1 of 1..."]


def test_sanitize_summary_markdown_strips_script_and_escapes_html() -> None:
    raw = (
        "```markdown\n"
        "## Main Heading\n"
        "<script>alert('xss')</script>\n"
        "### Subheading\n"
        "- **Bold term** and <b>inline html</b>.\n"
        "```"
    )
    cleaned = sanitize_summary_markdown(raw)

    assert "<script>" not in cleaned
    assert "alert" not in cleaned
    assert "&lt;b&gt;inline html&lt;/b&gt;" in cleaned
    assert "## Main Heading" in cleaned
    assert "### Subheading" in cleaned
    assert "- **Bold term**" in cleaned


def test_summarizer_keeps_gemini_client_retry_and_fallback() -> None:
    class FakeHttpError(Exception):
        def __init__(self, code: int) -> None:
            super().__init__(f"{code} UNAVAILABLE")
            self.code = code

    class ScriptedModels:
        def __init__(self) -> None:
            self.calls: list[str] = []
            self._outcomes = [
                FakeHttpError(503),
                FakeHttpError(503),
                "## Fallback Summary\n- **Recovered** cleanly.",
            ]

        def generate_content(self, model: str, contents: str, config=None):
            self.calls.append(model)
            outcome = self._outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return type("Resp", (), {"text": outcome})()

    models = ScriptedModels()
    client = GeminiClient(
        api_key="dummy-test-key",
        sdk_client=type("FakeSdk", (), {"models": models})(),
    )
    units = _make_slide_units(1, text_size=20)

    result = summarize_document(units, llm_client=client, style="Short")
    assert models.calls == [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
    ]
    assert "## Fallback Summary" in result.markdown
