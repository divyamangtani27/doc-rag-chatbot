"""Streamlit web interface for the Document RAG Chatbot."""

import streamlit as st

from src.config import MAX_FILES
from src.rag_engine import GeminiClient, RagEngine, RagError, RagResponse, redact_secrets
from src.ui_helpers import (
    EXAMPLE_QUESTIONS,
    NOT_FOUND_MESSAGE,
    SUMMARY_REDIRECT_MESSAGE,
    SourcePreviewItem,
    build_source_previews,
    format_source_attribution,
    format_source_chips_html,
    has_env_api_key,
    highlight_evidence_html,
    index_uploaded_files,
    is_summary_request,
    resolve_session_api_key,
    validate_upload_batch,
)
from src.vector_store import LocalEmbedder


@st.cache_resource
def get_embedder() -> LocalEmbedder:
    """Cache the local sentence-transformers model across Streamlit reruns."""
    return LocalEmbedder()


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        html, body, [class*="css"] {
            font-size: 16px;
            line-height: 1.6;
        }
        .step-pill {
            background-color: #f0fdfa;
            border: 1px solid #99f6e4;
            border-radius: 10px;
            padding: 12px 14px;
            color: #0f172a;
            height: 100%;
        }
        .step-title {
            color: #0f766e;
            font-weight: 700;
            font-size: 1.02rem;
            margin-bottom: 4px;
        }
        .empty-card {
            background-color: #f8fafc;
            border: 2px dashed #0f766e;
            border-radius: 12px;
            padding: 20px 22px;
            margin: 12px 0 18px 0;
            color: #0f172a;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_session_state() -> None:
    defaults = {
        "vector_store": None,
        "indexed_files": [],
        "chunk_count": 0,
        "chat_history": [],
        "latest_previews": [],
        "upload_errors": [],
        "pending_question": None,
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
    st.session_state.upload_errors = []
    st.session_state.pending_question = None


def _render_header() -> None:
    st.title("Document RAG Chatbot")
    st.caption("Ask questions grounded in your PDF, PowerPoint, and Word files—with automatic Gemini fallback.")

    col1, col2, col3 = st.columns(3)
    col1.markdown(
        '<div class="step-pill"><div class="step-title">1. Upload</div>'
        f"Attach up to {MAX_FILES} files (PDF, PPTX, DOCX) using <b>+</b> below.</div>",
        unsafe_allow_html=True,
    )
    col2.markdown(
        '<div class="step-pill"><div class="step-title">2. Wait for &quot;Ready&quot;</div>'
        "Files are read, split into chunks, and indexed automatically.</div>",
        unsafe_allow_html=True,
    )
    col3.markdown(
        '<div class="step-pill"><div class="step-title">3. Ask</div>'
        "Get answers with exact page/slide/section sources, or Gemini fallback.</div>",
        unsafe_allow_html=True,
    )


def _render_sidebar() -> tuple[str, bool]:
    with st.sidebar:
        st.header("Controls")

        sidebar_key = st.text_input(
            "Gemini API Key (optional)",
            type="password",
            placeholder="Using GEMINI_API_KEY from .env",
            help="Session-only override. Never saved or shown in the UI.",
        )
        if sidebar_key.strip():
            st.caption("Key source: Session input (not saved)")
        elif has_env_api_key():
            st.caption("Key source: .env file detected")
        else:
            st.error("Missing Gemini API key. Add GEMINI_API_KEY to .env or paste it above.")

        st.divider()
        show_debug = st.checkbox("Show retrieved chunks and scores", value=False)

        if st.button("Clear documents", use_container_width=True):
            _clear_documents()
            st.rerun()

        st.subheader("Indexed Files")
        if st.session_state.indexed_files:
            for name in st.session_state.indexed_files:
                st.markdown(f"- `{name}`")
            st.caption(f"Total chunks: {st.session_state.chunk_count}")
        else:
            st.caption("No documents indexed yet.")

        return sidebar_key, show_debug


def _render_empty_state() -> None:
    st.markdown(
        f"""
        <div class="empty-card">
            <h3 style="margin-top: 0; color: #0f766e;">Start in 3 quick steps</h3>
            <p style="margin-bottom: 8px;">
                <b>1. Upload:</b> Click the <b>+</b> in the box below to attach up to {MAX_FILES} files (PDF, PPTX, DOCX).<br>
                <b>2. Wait for &quot;Ready&quot;:</b> Indexing starts automatically as soon as you send your files.<br>
                <b>3. Ask:</b> Type your own question or click one of the example buttons.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_retrieved_chunks(response: RagResponse) -> None:
    with st.expander(f"Closest passages and similarity scores (top score: {response.top_score:.2f})", expanded=True):
        if not response.retrieved_chunks:
            st.caption("No chunks retrieved.")
            return
        for idx, item in enumerate(response.retrieved_chunks, start=1):
            st.markdown(
                f"**#{idx} — `{item.chunk.source_file}` ({item.chunk.location}) | Score: `{item.score:.3f}`**"
            )
            st.text(item.chunk.text)


def _render_assistant_turn(
    idx: int,
    entry: dict,
    previews: list[SourcePreviewItem],
    show_debug: bool,
) -> None:
    if entry.get("kind") == "info":
        st.info(entry["message"])
        return

    response: RagResponse = entry["response"]
    if response.from_documents:
        st.success(response.label)
        st.markdown(response.answer)

        summary_line, chips = format_source_attribution(response)
        if chips:
            st.markdown(format_source_chips_html(chips), unsafe_allow_html=True)
        else:
            st.caption(summary_line)

        if previews:
            with st.expander("Source preview (highlighted evidence)", expanded=True):
                for preview in previews:
                    st.caption(f"{preview.source_file} — {preview.location} (score: {preview.score:.2f})")
                    st.markdown(
                        highlight_evidence_html(preview.chunk_text, preview.evidence_sentences),
                        unsafe_allow_html=True,
                    )
    else:
        st.warning(NOT_FOUND_MESSAGE)
        st.caption("Not found in any uploaded document")
        st.info(response.label)
        st.markdown(response.answer)

        st.caption("What next?")
        c1, c2, c3 = st.columns(3)
        if c1.button("Try rephrasing", key=f"rephrase_{idx}", use_container_width=True):
            entry["next_tip"] = "Tip: try using specific keywords, names, or section titles from your documents."
        if c2.button("Upload another file", key=f"upload_more_{idx}", use_container_width=True):
            entry["next_tip"] = f"Click the + button in the chat box below to attach up to {MAX_FILES} files."
        if c3.button("Show closest passages anyway", key=f"show_passages_{idx}", use_container_width=True):
            entry["show_passages"] = not entry.get("show_passages", False)
            st.rerun()

        if entry.get("next_tip"):
            st.info(entry["next_tip"])

    if show_debug or entry.get("show_passages"):
        _render_retrieved_chunks(response)


def _handle_file_uploads(uploaded_files: list) -> bool:
    """Validate and automatically index newly attached files with a progress bar."""
    st.session_state.upload_errors = []
    file_pairs, batch_error = validate_upload_batch(uploaded_files, max_files=MAX_FILES)
    if batch_error:
        st.session_state.upload_errors = [batch_error]
        return False

    progress_bar = st.progress(0.0, text="Starting indexing...")
    store, indexed, errors, chunk_count = index_uploaded_files(
        file_pairs,
        embedder=get_embedder(),
        progress_callback=lambda pct, msg: progress_bar.progress(pct, text=msg),
    )
    progress_bar.empty()

    if errors:
        st.session_state.upload_errors = errors
    if store is None:
        return False

    st.session_state.vector_store = store
    st.session_state.indexed_files = indexed
    st.session_state.chunk_count = chunk_count
    st.session_state.latest_previews = []
    return True


def _process_question(question: str, sidebar_key: str) -> None:
    """Run RAG or show summary redirect, storing the result in session_state."""
    st.session_state.latest_previews = []
    st.session_state.upload_errors = []

    if is_summary_request(question):
        st.session_state.chat_history.append(
            {"question": question, "kind": "info", "message": SUMMARY_REDIRECT_MESSAGE}
        )
        st.rerun()
        return

    if st.session_state.vector_store is None:
        st.error(f"No documents are indexed yet. Click the + in the box below to attach up to {MAX_FILES} files.")
        return

    with st.status("Searching your documents...", expanded=True) as status:
        try:
            api_key = resolve_session_api_key(sidebar_key)
            client = GeminiClient(api_key=api_key)
            engine = RagEngine(vector_store=st.session_state.vector_store, llm_client=client)
            response = engine.answer_question(
                question,
                status_callback=lambda msg: status.update(label=msg, state="running"),
            )
            status.update(label="Done!", state="complete", expanded=False)
        except (RagError, ValueError) as exc:
            status.update(label="Request could not be completed", state="error", expanded=False)
            st.error(redact_secrets(str(exc)))
            return
        except Exception:
            status.update(label="Request could not be completed", state="error", expanded=False)
            st.error("An unexpected error occurred while answering your question. Please try again.")
            return

    previews = build_source_previews(response)
    st.session_state.chat_history.append(
        {"question": question, "kind": "rag", "response": response, "show_passages": False}
    )
    st.session_state.latest_previews = previews
    st.rerun()


def _render_chat_tab(sidebar_key: str, show_debug: bool) -> None:
    if st.session_state.indexed_files:
        st.success(
            f"Ready: {len(st.session_state.indexed_files)} document(s), "
            f"{st.session_state.chunk_count} chunks"
        )
    else:
        _render_empty_state()

    for err in st.session_state.upload_errors:
        st.error(err)

    st.caption("Try an example question:")
    q_cols = st.columns(len(EXAMPLE_QUESTIONS))
    for i, sample_q in enumerate(EXAMPLE_QUESTIONS):
        if q_cols[i].button(sample_q, key=f"example_q_{i}", use_container_width=True):
            st.session_state.pending_question = sample_q
            st.rerun()

    history = st.session_state.chat_history
    for idx, entry in enumerate(history):
        with st.chat_message("user"):
            st.markdown(entry["question"])
        with st.chat_message("assistant"):
            is_latest = idx == len(history) - 1
            previews = st.session_state.latest_previews if is_latest else []
            _render_assistant_turn(idx, entry, previews=previews, show_debug=show_debug)

    submission = st.chat_input(
        f"Ask a question or click + to attach up to {MAX_FILES} files (PDF, PPTX, DOCX)...",
        accept_file="multiple",
        file_type=["pdf", "pptx", "docx"],
    )

    queued_question = st.session_state.pop("pending_question", None)

    if submission is not None:
        files = list(submission.files) if getattr(submission, "files", None) else []
        typed_text = (getattr(submission, "text", "") or "").strip()

        if files:
            indexed_ok = _handle_file_uploads(files)
            if not typed_text:
                st.rerun()
            if not indexed_ok and st.session_state.vector_store is None:
                st.rerun()

        if typed_text:
            _process_question(typed_text, sidebar_key)
    elif queued_question:
        _process_question(queued_question, sidebar_key)


def main() -> None:
    st.set_page_config(page_title="Document RAG Chatbot", page_icon="📚", layout="wide")
    _inject_styles()
    _init_session_state()

    _render_header()
    sidebar_key, show_debug = _render_sidebar()

    tab_chat, tab_summary, tab_mindmap = st.tabs(["Chat", "Summary", "Mind map"])
    with tab_chat:
        _render_chat_tab(sidebar_key, show_debug)
    with tab_summary:
        st.info("Coming soon in Milestone 5: page/slide range and full-document summaries.")
    with tab_mindmap:
        st.info("Coming soon in Milestone 5: interactive Graphviz mind maps of your documents.")


if __name__ == "__main__":
    main()
