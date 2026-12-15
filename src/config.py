"""Central configuration constants for the Document RAG Chatbot."""

# File types the uploader and document loaders accept
SUPPORTED_EXTENSIONS: tuple[str, ...] = (".pdf", ".pptx", ".docx")

# Text chunking settings (in characters)
CHUNK_SIZE: int = 500
CHUNK_OVERLAP: int = 80

# Local embedding model (small, fast, free, runs on CPU)
EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"

# Retrieval & relevance gate settings
TOP_K_RESULTS: int = 4
RELEVANCE_THRESHOLD: float = 0.35

# Gemini model settings (current free-tier Flash model verified on ai.google.dev)
GEMINI_MODEL_NAME: str = "gemini-3.5-flash-lite"
GEMINI_TIMEOUT_SECONDS: int = 20

# Special token used by the grounded prompt to signal "answer not in docs"
NOT_IN_DOCS_TOKEN: str = "NOT_IN_DOCS"
