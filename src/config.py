"""Central configuration constants for the Document RAG Chatbot."""

# File types and upload limits
SUPPORTED_EXTENSIONS: tuple[str, ...] = (".pdf", ".pptx", ".docx")
MAX_FILES: int = 3

# Text chunking settings (in characters)
CHUNK_SIZE: int = 500
CHUNK_OVERLAP: int = 80

# Local embedding model (small, fast, free, runs on CPU)
EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"

# Retrieval & relevance gate settings
TOP_K_RESULTS: int = 4
RELEVANCE_THRESHOLD: float = 0.35

# Gemini model and reliability settings (current free-tier models verified on ai.google.dev)
GEMINI_MODEL_NAME: str = "gemini-3.5-flash-lite"
GEMINI_FALLBACK_MODEL: str = "gemini-3.8-flash"
GEMINI_TIMEOUT_SECONDS: int = 40
GEMINI_TOTAL_WAIT_SECONDS: int = 90
GEMINI_THINKING_LEVEL: str = "LOW"

# Special token used by the grounded prompt to signal "answer not in docs"
NOT_IN_DOCS_TOKEN: str = "NOT_IN_DOCS"
