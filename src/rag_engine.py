"""RAG engine: two-layer relevance gate, evidence extraction, and reliable Gemini calls.

Flow:
1. Search the FAISS VectorStore for the closest document chunks.
2. Layer 1 (Math Gate): If the top cosine similarity score is below
   `RELEVANCE_THRESHOLD`, skip document answering and use Gemini fallback.
3. Layer 2 (LLM Grounding Guard): Ask Gemini to answer strictly from the
   retrieved chunks as JSON containing `found`, `answer`, and verbatim
   `evidence` quotes. If `found` is false (or JSON is malformed), switch
   cleanly to Gemini fallback.
4. Reliability: `GeminiClient` uses a 40s per-request timeout and 90s total wait
   cap. On timeout or 5xx ServerError, it retries the main model once and then
   tries `GEMINI_FALLBACK_MODEL` before raising a friendly error with HTTP status.
"""

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Callable, Protocol

from dotenv import load_dotenv

from src.chunker import TextChunk
from src.config import (
    GEMINI_FALLBACK_MODEL,
    GEMINI_MODEL_NAME,
    GEMINI_THINKING_LEVEL,
    GEMINI_TIMEOUT_SECONDS,
    GEMINI_TOTAL_WAIT_SECONDS,
    NOT_IN_DOCS_TOKEN,
    RELEVANCE_THRESHOLD,
    TOP_K_RESULTS,
)
from src.vector_store import SearchResult, VectorStore

FROM_DOCS_LABEL = "From your documents"
SUMMARY_LABEL = "From your documents (summary)"
FALLBACK_LABEL = "Not found in your documents. This answer comes from Gemini."
MAX_SUMMARY_CHUNKS = 30
_PLACEHOLDER_KEY = "your_gemini_api_key_here"
StatusCallback = Callable[[str], None]


class RagError(Exception):
    """Base error for failures in the RAG / Gemini pipeline."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class MissingApiKeyError(RagError):
    """Raised when GEMINI_API_KEY is missing or left as the example placeholder."""


class RateLimitError(RagError):
    """Raised when the Gemini API free-tier rate limit is exceeded."""


class RequestTimeoutError(RagError):
    """Raised when a Gemini API request times out."""


class ServerError(RagError):
    """Raised when the Gemini API returns a 5xx server error."""


class GeminiApiError(RagError):
    """Raised on unexpected Gemini API failures without exposing secrets."""


class LLMClient(Protocol):
    """Minimal interface for text generation so tests can pass a fake client."""

    def generate(
        self,
        prompt: str,
        status_callback: StatusCallback | None = None,
    ) -> str:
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
    relevance_threshold: float = RELEVANCE_THRESHOLD


_DEFAULT_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def load_gemini_api_key(dotenv_path: Path | str | None = None) -> str:
    """Load GEMINI_API_KEY strictly from .env / environment variables."""
    env_file = Path(dotenv_path) if dotenv_path is not None else _DEFAULT_ENV_PATH
    load_dotenv(dotenv_path=env_file, override=False)
    api_key = (os.environ.get("GEMINI_API_KEY") or "").strip()

    if not api_key or api_key == _PLACEHOLDER_KEY:
        raise MissingApiKeyError(
            "GEMINI_API_KEY is missing. Add your free key to .env or paste it in the sidebar."
        )
    return api_key


def redact_secrets(text: str) -> str:
    """Mask API key-like tokens or key query parameters in error messages."""
    redacted = re.sub(r"AIza[0-9A-Za-z_-]{10,}", "[REDACTED_KEY]", text)
    redacted = re.sub(r"(?i)(key=)[^&\s]+", r"\1[REDACTED_KEY]", redacted)
    return redacted


def _extract_status_code(exc: Exception) -> int | None:
    """Extract an HTTP 4xx/5xx status code from SDK exceptions or error text."""
    code = getattr(exc, "code", None)
    if isinstance(code, int) and 400 <= code < 600:
        return code

    match = re.search(r"\b([45]\d{2})\b", str(exc))
    return int(match.group(1)) if match else None


def _classify_api_error(exc: Exception) -> RagError:
    """Map raw SDK exceptions to friendly errors with HTTP status and zero secrets."""
    exc_type = type(exc).__name__.lower()
    message = str(exc).lower()
    status_code = _extract_status_code(exc)
    code_note = f" (HTTP {status_code})" if status_code is not None else ""

    if (
        isinstance(exc, TimeoutError)
        or status_code == 504
        or any(token in exc_type or token in message for token in ("timeout", "timed out", "deadline"))
    ):
        return RequestTimeoutError(
            f"Gemini request timed out{code_note}. Please try again.",
            status_code=status_code,
        )
    if status_code == 429 or any(
        token in message for token in ("rate limit", "resource_exhausted", "quota")
    ):
        resolved_code = status_code or 429
        return RateLimitError(
            f"Gemini free-tier rate limit reached (HTTP {resolved_code}). Please wait a minute and try again.",
            status_code=resolved_code,
        )
    if (status_code is not None and 500 <= status_code < 600) or any(
        token in exc_type or token in message
        for token in ("servererror", "unavailable", "internal", "service unavailable")
    ):
        return ServerError(
            f"Gemini server error{code_note}. Please try again in a moment.",
            status_code=status_code,
        )
    if status_code in (401, 403) or any(
        token in message for token in ("api key", "unauthenticated", "permission")
    ):
        return GeminiApiError(
            f"Gemini rejected the API key{code_note}. Check GEMINI_API_KEY in .env or the sidebar.",
            status_code=status_code,
        )
    return GeminiApiError(
        f"Could not get a response from Gemini right now{code_note}. Please try again.",
        status_code=status_code,
    )


class GeminiClient:
    """Reliable Gemini API wrapper with timeout, retry, fallback model, and thinking config."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str = GEMINI_MODEL_NAME,
        fallback_model: str | None = GEMINI_FALLBACK_MODEL,
        timeout_seconds: int = GEMINI_TIMEOUT_SECONDS,
        total_wait_seconds: int = GEMINI_TOTAL_WAIT_SECONDS,
        thinking_level: str = GEMINI_THINKING_LEVEL,
        time_fn: Callable[[], float] = time.monotonic,
        sdk_client=None,
    ) -> None:
        self._api_key = api_key if api_key is not None else load_gemini_api_key()
        self.model_name = model_name
        self.fallback_model = fallback_model
        self.timeout_seconds = timeout_seconds
        self.total_wait_seconds = total_wait_seconds
        self.thinking_level = thinking_level
        self._time_fn = time_fn
        self._sdk_client = sdk_client
        self._client = None

    def _build_sdk_client(self, timeout_ms: int):
        from google import genai
        from google.genai import types

        return genai.Client(
            api_key=self._api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )

    def _get_client(self, timeout_seconds: float | None = None):
        if self._sdk_client is not None:
            return self._sdk_client

        effective_seconds = self.timeout_seconds if timeout_seconds is None else timeout_seconds
        timeout_ms = max(1000, int(math.ceil(effective_seconds * 1000)))

        if self._client is None:
            self._client = self._build_sdk_client(timeout_ms)
            return self._client

        # Use a shorter-timeout client only when capped by the total wait budget.
        if timeout_seconds is not None and effective_seconds < self.timeout_seconds:
            return self._build_sdk_client(timeout_ms)
        return self._client

    def _build_generate_config(self):
        from google.genai import types

        return types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_level=self.thinking_level)
        )

    def _call_model(self, model_name: str, prompt: str, remaining_seconds: float) -> str:
        """Execute one Gemini request and return stripped answer text."""
        per_call_timeout = min(float(self.timeout_seconds), remaining_seconds)
        try:
            client = self._get_client(timeout_seconds=per_call_timeout)
            config = self._build_generate_config()
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config,
            )
        except RagError:
            raise
        except Exception as exc:
            raise _classify_api_error(exc) from exc

        text = (getattr(response, "text", None) or "").strip()
        if not text:
            raise GeminiApiError("Gemini returned an empty response. Please try again.")
        return text

    def generate(
        self,
        prompt: str,
        status_callback: StatusCallback | None = None,
    ) -> str:
        """Call the main model, retrying once and then trying `fallback_model` on 5xx/timeout."""
        attempts: list[tuple[str, str | None]] = [
            (self.model_name, None),
            (
                self.model_name,
                f"{self.model_name} timed out or hit a server error — retrying once...",
            ),
        ]
        if self.fallback_model and self.fallback_model != self.model_name:
            attempts.append(
                (
                    self.fallback_model,
                    f"Retrying with fallback model {self.fallback_model}...",
                )
            )

        start_time = self._time_fn()
        last_error: RagError | None = None

        for model_name, status_message in attempts:
            elapsed = self._time_fn() - start_time
            remaining = float(self.total_wait_seconds) - elapsed
            if last_error is not None and remaining <= 0:
                break

            if status_message and status_callback is not None:
                status_callback(status_message)

            try:
                return self._call_model(
                    model_name,
                    prompt,
                    remaining_seconds=max(1.0, remaining),
                )
            except (RequestTimeoutError, ServerError) as exc:
                last_error = exc
                continue

        assert last_error is not None
        raise last_error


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
        "4. Return valid JSON ONLY, with no extra commentary or markdown.\n\n"
        f"Excerpts:\n{excerpts_text}\n\n"
        f"Question: {question}"
    )


_SUMMARY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(summarize|summarise|summary|key\s+takeaways?|main\s+takeaways?|"
        r"takeaways?|main\s+points?|key\s+points?|overview|gist)\b",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"\bwhat\s+is\s+(?:this|it|the\s+(?:document|doc|file|pdf|ppt|pptx|"
        r"presentation|deck|slides|word|docx))\s+about\b",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"\bexplain\s+(?:this|the)\s+(?:document|doc|file|pdf|ppt|pptx|"
        r"presentation|deck|slides|word|docx)\b",
        flags=re.IGNORECASE,
    ),
)


def is_summary_request(question: str) -> bool:
    """Return True if `question` asks for a summary, overview, or key takeaways."""
    return any(pattern.search(question) for pattern in _SUMMARY_PATTERNS)


def select_representative_chunks(
    chunks: list[TextChunk],
    max_chunks: int = MAX_SUMMARY_CHUNKS,
) -> list[TextChunk]:
    """Pick representative chunks spread across the uploaded document(s)."""
    if not chunks or max_chunks <= 0:
        return []

    first_per_location: list[TextChunk] = []
    seen_locations: set[tuple[str, str]] = set()
    for chunk in chunks:
        key = (chunk.source_file, chunk.location)
        if key not in seen_locations:
            seen_locations.add(key)
            first_per_location.append(chunk)

    pool = chunks if len(first_per_location) == 1 and len(chunks) > 1 else first_per_location
    if len(pool) <= max_chunks:
        return pool

    # Downsample evenly from start to end so coverage spans the full document.
    step = len(pool) / max_chunks
    return [pool[int(i * step)] for i in range(max_chunks)]


def _build_summary_prompt(question: str, chunks: list[TextChunk]) -> str:
    """Build a strict whole-document summary prompt from representative excerpts."""
    excerpt_blocks = [
        f"[Excerpt {idx} | File: {chunk.source_file} | {chunk.location}]\n{chunk.text}"
        for idx, chunk in enumerate(chunks, start=1)
    ]
    excerpts_text = "\n\n".join(excerpt_blocks)

    return (
        "You are a careful assistant summarizing the user's uploaded documents.\n"
        "Rules:\n"
        "1. Summarize ONLY from the document excerpts provided below. Do NOT invent or use outside facts.\n"
        "2. Organize the summary clearly (for example with concise bullet points) and note the "
        "relevant file names and page/slide/section references.\n\n"
        f"Excerpts:\n{excerpts_text}\n\n"
        f"Request: {question}"
    )


def _build_fallback_prompt(question: str, uploaded_files: list[str] | None = None) -> str:
    """Build a general-knowledge prompt when uploaded documents do not answer the question."""
    if uploaded_files:
        files_list = ", ".join(uploaded_files)
        return (
            f"The user HAS already uploaded document(s) ({files_list}), and our search "
            "did not find a relevant passage inside those files for this question.\n"
            "Rules:\n"
            "1. NEVER say the user forgot to attach or upload a file, and never ask them to upload it.\n"
            "2. Answer the question clearly and concisely using general knowledge.\n\n"
            f"Question: {question}"
        )

    return (
        "Answer the user's question clearly and concisely.\n\n"
        f"Question: {question}"
    )


def _strip_json_fences(raw_text: str) -> str:
    """Remove optional ```json ... ``` fences around an LLM JSON response."""
    cleaned = raw_text.strip()
    fence_match = re.match(
        r"^```(?:json)?\s*(.*?)\s*```$",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def _parse_json_lenient(raw_text: str) -> dict | None:
    """Parse JSON safely, tolerating fenced output or surrounding prose."""
    stripped = _strip_json_fences(raw_text)
    if not stripped or stripped == NOT_IN_DOCS_TOKEN:
        return None

    for candidate in (stripped,):
        try:
            parsed = json.loads(candidate)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            pass

    brace_match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
    if brace_match:
        try:
            parsed = json.loads(brace_match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _find_exact_quote_in_chunk(quote: str, chunk_text: str) -> str | None:
    """Verify `quote` exists in `chunk_text` (exact, whitespace, or case-insensitive match)."""
    clean_quote = quote.strip()
    if not clean_quote:
        return None
    if clean_quote in chunk_text:
        return clean_quote

    tokens = clean_quote.split()
    if not tokens:
        return None
    pattern = r"\s+".join(re.escape(token) for token in tokens)
    for flags in (0, re.IGNORECASE):
        match = re.search(pattern, chunk_text, flags=flags)
        if match:
            return match.group(0)
    return None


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
    payload = _parse_json_lenient(raw_output)
    if payload is None or not payload.get("found"):
        return False, "", []

    answer = str(payload.get("answer", "")).strip()
    if not answer or answer == NOT_IN_DOCS_TOKEN:
        return False, "", []

    evidence = _extract_verified_evidence(payload.get("evidence", []), results)
    return True, answer, evidence


def _build_sources(
    results: list[SearchResult],
    evidence: list[EvidenceItem],
) -> list[SourceCitation]:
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

    def _call_llm(
        self,
        llm: LLMClient,
        prompt: str,
        status_callback: StatusCallback | None,
    ) -> str:
        if status_callback is None:
            return llm.generate(prompt)
        try:
            return llm.generate(prompt, status_callback=status_callback)
        except TypeError:
            # Support minimal fake test clients whose generate(prompt) takes 1 argument.
            return llm.generate(prompt)

    def answer_question(
        self,
        question: str,
        status_callback: StatusCallback | None = None,
    ) -> RagResponse:
        """Answer `question` using summary routing, grounded RAG, or Gemini fallback."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Please enter a non-empty question.")

        if not self.vector_store.chunks:
            raise RuntimeError("Vector index has not been built yet.")

        llm = self._get_llm()

        # Whole-document summary/overview path bypasses similarity filtering.
        if is_summary_request(cleaned_question):
            if status_callback is not None:
                status_callback("Searching your documents...")
            rep_chunks = select_representative_chunks(self.vector_store.chunks)
            if status_callback is not None:
                status_callback("Checking relevance...")
                status_callback("Asking Gemini...")
            summary_answer = self._call_llm(
                llm,
                _build_summary_prompt(cleaned_question, rep_chunks),
                status_callback,
            )
            if status_callback is not None:
                status_callback("Writing the answer...")
            rep_results = [SearchResult(chunk=c, score=1.0) for c in rep_chunks]
            return RagResponse(
                answer=summary_answer,
                from_documents=True,
                label=SUMMARY_LABEL,
                sources=_build_sources(rep_results, evidence=[]),
                evidence=[],
                top_score=1.0,
                retrieved_chunks=rep_results,
                relevance_threshold=self.relevance_threshold,
            )

        if status_callback is not None:
            status_callback("Searching your documents...")
        results = self.vector_store.search(cleaned_question, top_k=self.top_k)
        top_score = results[0].score if results else 0.0

        if status_callback is not None:
            status_callback("Checking relevance...")

        # Layer 1 (Math Gate): low similarity -> skip grounded call and use Gemini fallback.
        if results and top_score >= self.relevance_threshold:
            if status_callback is not None:
                status_callback("Asking Gemini...")
            grounded_raw = self._call_llm(
                llm,
                _build_grounded_prompt(cleaned_question, results),
                status_callback,
            )
            found, answer, evidence = _parse_grounded_output(grounded_raw, results)
            if found:
                if status_callback is not None:
                    status_callback("Writing the answer...")
                return RagResponse(
                    answer=answer,
                    from_documents=True,
                    label=FROM_DOCS_LABEL,
                    sources=_build_sources(results, evidence),
                    evidence=evidence,
                    top_score=top_score,
                    retrieved_chunks=results,
                    relevance_threshold=self.relevance_threshold,
                )

        # Layer 1 failed OR Layer 2 abstained -> clean Gemini fallback (zero fake citations).
        if status_callback is not None:
            status_callback("Asking Gemini...")
        uploaded_files = list(dict.fromkeys(c.source_file for c in self.vector_store.chunks))
        fallback_answer = self._call_llm(
            llm,
            _build_fallback_prompt(cleaned_question, uploaded_files=uploaded_files),
            status_callback,
        )
        if status_callback is not None:
            status_callback("Writing the answer...")
        return RagResponse(
            answer=fallback_answer,
            from_documents=False,
            label=FALLBACK_LABEL,
            sources=[],
            evidence=[],
            top_score=top_score,
            retrieved_chunks=results,
            relevance_threshold=self.relevance_threshold,
        )
