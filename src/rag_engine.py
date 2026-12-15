"""RAG engine: two-layer relevance gate, evidence extraction, and Gemini fallback.

Flow:
1. Search the FAISS VectorStore for the closest document chunks.
2. Layer 1 (Math Gate): If the top cosine similarity score is below
   `RELEVANCE_THRESHOLD`, skip document answering and use Gemini fallback.
3. Layer 2 (LLM Grounding Guard): Ask Gemini to answer strictly from the
   retrieved chunks as JSON containing `found`, `answer`, and verbatim
   `evidence` quotes. If `found` is false, switch cleanly to Gemini fallback.
4. Never mix the two: document answers return "From your documents" + sources +
   evidence sentences; fallback answers return "Not found in your documents.
   This answer comes from Gemini." with empty sources and evidence.
"""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from typing import Protocol

from dotenv import load_dotenv

from src.config import (
    GEMINI_MODEL_NAME,
    GEMINI_TIMEOUT_SECONDS,
    NOT_IN_DOCS_TOKEN,
    RELEVANCE_THRESHOLD,
    TOP_K_RESULTS,
)
from src.vector_store import SearchResult, VectorStore

FROM_DOCS_LABEL = "From your documents"
FALLBACK_LABEL = "Not found in your documents. This answer comes from Gemini."
_PLACEHOLDER_KEY = "your_gemini_api_key_here"


class RagError(Exception):
    """Base error for failures in the RAG / Gemini pipeline."""


class MissingApiKeyError(RagError):
    """Raised when GEMINI_API_KEY is missing or left as the example placeholder."""


class RateLimitError(RagError):
    """Raised when the Gemini API free-tier rate limit is exceeded."""


class RequestTimeoutError(RagError):
    """Raised when a Gemini API request times out."""


class GeminiApiError(RagError):
    """Raised on unexpected Gemini API failures without exposing secrets."""


class LLMClient(Protocol):
    """Minimal interface for text generation so tests can pass a fake client."""

    def generate(self, prompt: str) -> str:
        """Send `prompt` to an LLM and return its raw text response."""


@dataclass(frozen=True)
class EvidenceItem:
    """An exact supporting sentence from a chunk, used for UI highlighting."""

    sentence: str
    source_file: str
    location: str
    chunk_id: int


@dataclass(frozen=True)
class SourceCitation:
    """A retrieved document source supporting a grounded answer."""

    source_file: str
    location: str
    score: float
    snippet: str


@dataclass(frozen=True)
class RagResponse:
    """Complete response object returned to the UI."""

    answer: str
    from_documents: bool
    label: str
    sources: list[SourceCitation]
    evidence: list[EvidenceItem]
    top_score: float
    retrieved_chunks: list[SearchResult]


_DEFAULT_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def load_gemini_api_key(dotenv_path: Path | str | None = None) -> str:
    """Load GEMINI_API_KEY strictly from .env / environment variables."""
    env_file = Path(dotenv_path) if dotenv_path is not None else _DEFAULT_ENV_PATH
    load_dotenv(dotenv_path=env_file, override=False)
    api_key = (os.environ.get("GEMINI_API_KEY") or "").strip()

    if not api_key or api_key == _PLACEHOLDER_KEY:
        raise MissingApiKeyError(
            "GEMINI_API_KEY is missing. Add your free key to the .env file "
            "(copy .env.example to .env) and restart."
        )
    return api_key


def redact_secrets(text: str) -> str:
    """Mask API key-like tokens or key query parameters in error messages."""
    redacted = re.sub(r"AIza[0-9A-Za-z_-]{10,}", "[REDACTED_KEY]", text)
    redacted = re.sub(r"(?i)(key=)[^&\s]+", r"\1[REDACTED_KEY]", redacted)
    return redacted


def _classify_api_error(exc: Exception) -> RagError:
    """Map raw SDK exceptions to friendly errors without leaking any API key."""
    exc_type = type(exc).__name__.lower()
    message = str(exc).lower()

    if isinstance(exc, TimeoutError) or any(
        token in exc_type or token in message
        for token in ("timeout", "timed out", "deadline")
    ):
        return RequestTimeoutError(
            "Gemini request timed out. Please check your network connection and try again."
        )
    if any(token in message for token in ("429", "rate limit", "resource_exhausted", "quota")):
        return RateLimitError(
            "Gemini free-tier rate limit reached. Please wait a minute and try again."
        )
    if any(token in message for token in ("401", "403", "api key", "unauthenticated", "permission")):
        return GeminiApiError(
            "Gemini rejected the API key. Check GEMINI_API_KEY in your .env file."
        )
    return GeminiApiError("Could not get a response from Gemini right now. Please try again.")


class GeminiClient:
    """Real Gemini API wrapper using the official google-genai SDK."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str = GEMINI_MODEL_NAME,
        timeout_seconds: int = GEMINI_TIMEOUT_SECONDS,
    ) -> None:
        self._api_key = api_key if api_key is not None else load_gemini_api_key()
        self.model_name = model_name
        self.timeout_seconds = timeout_seconds
        self._client = None

    def _get_client(self):
        if self._client is None:
            from google import genai
            from google.genai import types

            # google-genai HttpOptions.timeout expects milliseconds.
            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(timeout=self.timeout_seconds * 1000),
            )
        return self._client

    def generate(self, prompt: str) -> str:
        """Generate a text completion from Gemini with friendly error handling."""
        try:
            client = self._get_client()
            response = client.models.generate_content(
                model=self.model_name,
                contents=prompt,
            )
        except RagError:
            raise
        except Exception as exc:
            raise _classify_api_error(exc) from exc

        text = (getattr(response, "text", None) or "").strip()
        if not text:
            raise GeminiApiError("Gemini returned an empty response. Please try again.")
        return text


def _build_grounded_prompt(question: str, results: list[SearchResult]) -> str:
    """Build a strict open-book prompt asking for JSON + verbatim evidence quotes."""
    excerpt_blocks = []
    for idx, result in enumerate(results, start=1):
        excerpt_blocks.append(
            f"[Excerpt {idx} | File: {result.chunk.source_file} | {result.chunk.location}]\n"
            f"{result.chunk.text}"
        )
    excerpts_text = "\n\n".join(excerpt_blocks)

    return (
        "You are a careful assistant answering questions ONLY from the provided document excerpts.\n"
        "Rules:\n"
        "1. Use ONLY facts explicitly present in the excerpts below. Do NOT use outside knowledge.\n"
        "2. If the excerpts do not contain enough information to answer the question, "
        'return JSON with "found": false, "answer": "", and "evidence": [].\n'
        "3. If the excerpts DO answer the question, return JSON with:\n"
        '   - "found": true\n'
        '   - "answer": clear, concise answer grounded strictly in the excerpts\n'
        '   - "evidence": a list of objects {"excerpt_number": <int>, "quote": "<exact verbatim sentence or phrase copied from that excerpt>"}\n'
        "4. Return valid JSON ONLY, with no extra commentary.\n\n"
        f"Excerpts:\n{excerpts_text}\n\n"
        f"Question: {question}"
    )


def _build_fallback_prompt(question: str) -> str:
    """Build a clean general-knowledge prompt when documents do not cover the question."""
    return (
        "Answer the user's question clearly and concisely.\n\n"
        f"Question: {question}"
    )


def _strip_json_fences(raw_text: str) -> str:
    """Remove optional ```json ... ``` fences around an LLM JSON response."""
    cleaned = raw_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def _find_exact_quote_in_chunk(quote: str, chunk_text: str) -> str | None:
    """Verify `quote` exists in `chunk_text` (exact or whitespace-normalized match)."""
    clean_quote = quote.strip()
    if not clean_quote:
        return None
    if clean_quote in chunk_text:
        return clean_quote

    # Fall back to whitespace-insensitive regex so minor line-wrap differences still match.
    tokens = clean_quote.split()
    if not tokens:
        return None
    pattern = r"\s+".join(re.escape(token) for token in tokens)
    match = re.search(pattern, chunk_text)
    return match.group(0) if match else None


def _extract_verified_evidence(
    raw_evidence: object,
    results: list[SearchResult],
) -> list[EvidenceItem]:
    """Match LLM-reported quotes back to actual retrieved chunks."""
    if not isinstance(raw_evidence, list):
        return []

    verified: list[EvidenceItem] = []
    seen: set[tuple[int, str]] = set()

    for item in raw_evidence:
        if isinstance(item, dict):
            quote = str(item.get("quote", "")).strip()
            excerpt_num = item.get("excerpt_number")
        elif isinstance(item, str):
            quote = item.strip()
            excerpt_num = None
        else:
            continue

        if not quote:
            continue

        candidate_results = results
        if isinstance(excerpt_num, int) and 1 <= excerpt_num <= len(results):
            candidate_results = [results[excerpt_num - 1]]

        for result in candidate_results:
            matched_text = _find_exact_quote_in_chunk(quote, result.chunk.text)
            if matched_text is None:
                continue
            key = (result.chunk.chunk_id, matched_text)
            if key in seen:
                continue
            seen.add(key)
            verified.append(
                EvidenceItem(
                    sentence=matched_text,
                    source_file=result.chunk.source_file,
                    location=result.chunk.location,
                    chunk_id=result.chunk.chunk_id,
                )
            )
            break

    return verified


def _parse_grounded_output(
    raw_output: str,
    results: list[SearchResult],
) -> tuple[bool, str, list[EvidenceItem]]:
    """Parse Layer-2 JSON output into `(found, answer, verified_evidence)`."""
    stripped = _strip_json_fences(raw_output)
    if not stripped or stripped == NOT_IN_DOCS_TOKEN:
        return False, "", []

    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        if NOT_IN_DOCS_TOKEN in stripped:
            return False, "", []
        return False, "", []

    if not isinstance(payload, dict) or not payload.get("found"):
        return False, "", []

    answer = str(payload.get("answer", "")).strip()
    if not answer or answer == NOT_IN_DOCS_TOKEN:
        return False, "", []

    evidence = _extract_verified_evidence(payload.get("evidence", []), results)
    return True, answer, evidence


def _build_sources(results: list[SearchResult], evidence: list[EvidenceItem]) -> list[SourceCitation]:
    """Build deduplicated source citations, prioritizing chunks with matched evidence."""
    evidence_chunk_ids = {item.chunk_id for item in evidence}
    ordered_results = (
        [r for r in results if r.chunk.chunk_id in evidence_chunk_ids]
        if evidence_chunk_ids
        else results
    )

    sources: list[SourceCitation] = []
    seen_locations: set[tuple[str, str]] = set()
    for result in ordered_results:
        key = (result.chunk.source_file, result.chunk.location)
        if key in seen_locations:
            continue
        seen_locations.add(key)
        sources.append(
            SourceCitation(
                source_file=result.chunk.source_file,
                location=result.chunk.location,
                score=result.score,
                snippet=result.chunk.text,
            )
        )
    return sources


class RagEngine:
    """Coordinates retrieval, the two-layer relevance gate, and Gemini fallback."""

    def __init__(
        self,
        vector_store: VectorStore,
        llm_client: LLMClient | None = None,
        relevance_threshold: float = RELEVANCE_THRESHOLD,
        top_k: int = TOP_K_RESULTS,
    ) -> None:
        self.vector_store = vector_store
        self.llm_client = llm_client
        self.relevance_threshold = relevance_threshold
        self.top_k = top_k

    def _get_llm(self) -> LLMClient:
        if self.llm_client is None:
            self.llm_client = GeminiClient()
        return self.llm_client

    def answer_question(self, question: str) -> RagResponse:
        """Answer `question` using uploaded docs when relevant, else Gemini fallback."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Please enter a non-empty question.")

        results = self.vector_store.search(cleaned_question, top_k=self.top_k)
        top_score = results[0].score if results else 0.0
        llm = self._get_llm()

        # Layer 1 (Math Gate): low similarity -> skip grounded call and use Gemini fallback.
        if results and top_score >= self.relevance_threshold:
            grounded_raw = llm.generate(_build_grounded_prompt(cleaned_question, results))
            found, answer, evidence = _parse_grounded_output(grounded_raw, results)
            if found:
                return RagResponse(
                    answer=answer,
                    from_documents=True,
                    label=FROM_DOCS_LABEL,
                    sources=_build_sources(results, evidence),
                    evidence=evidence,
                    top_score=top_score,
                    retrieved_chunks=results,
                )

        # Layer 1 failed OR Layer 2 abstained -> clean Gemini fallback (zero fake citations).
        fallback_answer = llm.generate(_build_fallback_prompt(cleaned_question))
        return RagResponse(
            answer=fallback_answer,
            from_documents=False,
            label=FALLBACK_LABEL,
            sources=[],
            evidence=[],
            top_score=top_score,
            retrieved_chunks=results,
        )
