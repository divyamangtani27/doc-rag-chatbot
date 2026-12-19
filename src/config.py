"""Central configuration constants for the Document RAG Chatbot."""

# File types and upload limits
SUPPORTED_EXTENSIONS: tuple[str, ...] = (".pdf", ".pptx", ".docx")
MAX_FILES: int = 3

# PDF text-quality check thresholds (detects missing spaces between words)
GLUED_AVG_TOKEN_LENGTH: float = 12.0
GLUED_LONG_TOKEN_LENGTH: int = 25
GLUED_MIN_LONG_TOKENS: int = 3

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

# Map-reduce summarizer settings
SUMMARY_BATCH_CHAR_LIMIT: int = 6000
MAX_SUMMARY_MAP_CALLS: int = 8

# Mind map tree caps
MINDMAP_MAX_DEPTH: int = 3
MINDMAP_MAX_BRANCHES: int = 6
MINDMAP_MAX_NODES: int = 25
MINDMAP_MAX_LABEL_WORDS: int = 8

# Special token used by the grounded prompt to signal "answer not in docs"
NOT_IN_DOCS_TOKEN: str = "NOT_IN_DOCS"
