"""Streamlit web interface for the Document RAG Chatbot."""

import streamlit as st

from src.config import MAX_FILES
from src.rag_engine import (
    GeminiClient,
    RagEngine,
    RagError,
    RagResponse,
    redact_secrets,
)
from src.ui_helpers import (
    SourcePreviewItem,
    build_source_previews,
    has_env_api_key,
    highlight_evidence_html,
    index_uploaded_files,
    resolve_session_api_key,
    validate_upload_batch,
)
from src.vector_store import LocalEmbedder


@st.cache_resource
def get_embedder() -> LocalEmbedder:
    """Cache the local sentence-transformers model across Streamlit reruns."""
    return LocalEmbedder()


def _init_session_state() -> None:
    defaults = {
        "vector_store": None,
        "indexed_files": [],
        "chunk_count": 0,
        "chat_history": [],
        "latest_previews": [],
        "uploader_key": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _clear_documents() -> None:
    st.session_state.vector_store = None
    st.session_state.indexed_files = []
    st.session_state.chunk_count = 0
    st.session_state.chat_history = []
    st.session_state.latest_previews = []
    st.session_state.uploader_key += 1


def _render_sidebar() -> tuple[str, bool]:
    with st.sidebar:
        st.header("Setup & Documents")

        sidebar_key = st.text_input(
            "Gemini API Key (optional override)",
            type="password",
            placeholder="Using GEMINI_API_KEY from .env",
            help="Stored only in this browser session. Leave blank to use your .env file.",
        )
        if sidebar_key.strip():
            st.caption("API key source: Session input (not saved to disk)")
        elif has_env_api_key():
            st.caption("API key source: .env file detected")
        else:
            st.warning("No API key found in .env yet. Add it to .env or paste above.")

        st.divider()

        uploaded_files = st.file_uploader(
            f"Upload up to {MAX_FILES} files (PDF, PPTX, DOCX)",
            type=["pdf", "pptx", "docx"],
            accept_multiple_files=True,
            key=f"uploader_{st.session_state.uploader_key}",
        )

        col1, col2 = st.columns(2)
        index_clicked = col1.button("Index files", type="primary", use_container_width=True)
        clear_clicked = col2.button("Clear documents", use_container_width=True)

        if clear_clicked:
            _clear_documents()
            st.rerun()

        if index_clicked:
            file_pairs, batch_error = validate_upload_batch(uploaded_files, max_files=MAX_FILES)
            if batch_error:
                st.warning(batch_error)
            else:
                with st.spinner("Reading files and building search index..."):
                    store, indexed, errors, chunk_count = index_uploaded_files(
                        file_pairs,
                        embedder=get_embedder(),
                    )
                for err in errors:
                    st.error(err)
                if store is not None:
                    st.session_state.vector_store = store
                    st.session_state.indexed_files = indexed
                    st.session_state.chunk_count = chunk_count
                    st.session_state.latest_previews = []
                    st.success(f"Indexed {len(indexed)} file(s) ({chunk_count} chunks).")

        if st.session_state.indexed_files:
            st.subheader("Indexed Documents")
            for name in st.session_state.indexed_files:
                st.markdown(f"- `{name}`")
            st.caption(f"Total searchable chunks: {st.session_state.chunk_count}")

        st.divider()
        show_debug = st.checkbox("Show retrieved chunks and scores", value=False)
        return sidebar_key, show_debug


def _render_assistant_turn(
    entry: dict,
    previews: list[SourcePreviewItem],
    show_debug: bool,
) -> None:
    response: RagResponse = entry["response"]
    if response.from_documents:
        st.success(response.label)
    else:
        st.info(response.label)

    st.markdown(response.answer)

    if response.from_documents and response.sources:
        st.markdown("**Sources:**")
        for src in response.sources:
            st.markdown(f"- `{src.source_file}` — {src.location}")

    if previews:
        with st.expander("Source preview (highlighted evidence)", expanded=True):
            for preview in previews:
                st.caption(
                    f"{preview.source_file} — {preview.location} (score: {preview.score:.2f})"
                )
                st.markdown(
                    highlight_evidence_html(preview.chunk_text, preview.evidence_sentences),
                    unsafe_allow_html=True,
                )

    if show_debug:
        with st.expander(f"Retrieved chunks and scores (top score: {response.top_score:.2f})"):
            if not response.retrieved_chunks:
                st.caption("No chunks retrieved.")
            for idx, item in enumerate(response.retrieved_chunks, start=1):
                st.markdown(
                    f"**#{idx} — `{item.chunk.source_file}` ({item.chunk.location}) | "
                    f"Score: `{item.score:.3f}`**"
                )
                st.text(item.chunk.text)


def main() -> None:
    st.set_page_config(page_title="Document RAG Chatbot", page_icon="📚", layout="wide")
    _init_session_state()

    st.title("Document RAG Chatbot")
    st.caption(
        "Ask questions grounded in your PDF, PowerPoint, and Word files—with automatic Gemini fallback."
    )

    sidebar_key, show_debug = _render_sidebar()

    chat_container = st.container()
    question = st.chat_input("Ask a question about your documents...")

    # Clear previous question's temporary highlight immediately when a new question arrives.
    if question is not None:
        st.session_state.latest_previews = []

    with chat_container:
        if not st.session_state.indexed_files:
            st.info(f"Upload and index up to {MAX_FILES} documents in the sidebar to begin.")

        history = st.session_state.chat_history
        for idx, entry in enumerate(history):
            with st.chat_message("user"):
                st.markdown(entry["question"])
            with st.chat_message("assistant"):
                is_latest = idx == len(history) - 1
                previews = st.session_state.latest_previews if is_latest else []
                _render_assistant_turn(entry, previews=previews, show_debug=show_debug)

        if question is None:
            return

        if st.session_state.vector_store is None:
            st.warning("Please upload and index at least one document in the sidebar first.")
            return

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            status_placeholder = st.empty()
            try:
                api_key = resolve_session_api_key(sidebar_key)
                client = GeminiClient(api_key=api_key)
                engine = RagEngine(vector_store=st.session_state.vector_store, llm_client=client)

                with st.spinner("Searching documents and generating answer..."):
                    response = engine.answer_question(
                        question,
                        status_callback=lambda msg: status_placeholder.info(msg),
                    )
                status_placeholder.empty()
            except (RagError, ValueError) as exc:
                status_placeholder.empty()
                st.error(redact_secrets(str(exc)))
                return
            except Exception:
                status_placeholder.empty()
                st.error("An unexpected error occurred while answering your question.")
                return

            previews = build_source_previews(response)
            st.session_state.chat_history.append({"question": question, "response": response})
            st.session_state.latest_previews = previews
            _render_assistant_turn(
                {"question": question, "response": response},
                previews=previews,
                show_debug=show_debug,
            )


if __name__ == "__main__":
    main()
