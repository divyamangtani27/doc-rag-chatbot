"""Tiny one-call smoke test verifying .env + Gemini API connectivity."""

import sys

from src.rag_engine import GeminiClient, RagError, redact_secrets


def main() -> int:
    try:
        client = GeminiClient()  # Reads GEMINI_API_KEY strictly from .env, 20s timeout
        answer = client.generate("Reply in one short sentence: what does RAG stand for?")
        print(answer)
        return 0
    except RagError as exc:
        detail = redact_secrets(str(exc))
        cause_info = f" (cause: {type(exc.__cause__).__name__})" if exc.__cause__ else ""
        print(f"Error [{type(exc).__name__}]{cause_info}: {detail}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error [{type(exc).__name__}]: {redact_secrets(str(exc))}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
