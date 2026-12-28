"""Streamlit web interface for the Document RAG Chatbot."""

from pathlib import Path

import streamlit as st

from src.config import MAX_FILES
from src.mindmap import (
    MINDMAP_LEGEND,
    MindMapParseError,
    generate_mindmap,
    mindmap_to_dot,
    mindmap_to_markdown,
)
from src.rag_engine import GeminiClient, RagEngine, RagError, RagResponse, redact_secrets
from src.summarizer import (
    SummaryRangeError,
    SummaryResult,
    get_document_bounds,
    summarize_document,
)
from src.ui_helpers import (
    EXAMPLE_QUESTIONS,
    MAX_VISIBLE_CHIPS,
    CitationItem,
    build_citation_items,
    find_cached_entry_for_file,
    format_glued_page_warnings,
    format_not_found_detail,
    format_single_file_chip_html,
    has_env_api_key,
    highlight_evidence_html,
    index_uploaded_bundle,
    make_summary_cache_key,
    resolve_session_api_key,
    split_citation_chips,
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
        [data-testid="stMarkdownContainer"] h2 {
            font-size: 1.45rem;
            font-weight: 700;
            color: #0f172a;
            margin-top: 1.15rem;
            margin-bottom: 0.45rem;
        }
        [data-testid="stMarkdownContainer"] h3 {
            font-size: 1.16rem;
            font-weight: 600;
            color: #0f766e;
            margin-top: 0.9rem;
            margin-bottom: 0.35rem;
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
        "units_by_file": {},
        "chunk_count": 0,
        "chat_history": [],
        "latest_previews": [],
        "upload_errors": [],
        "pending_question": None,
        "summary_cache": {},
        "mindmap_cache": {},
        "active_summary_key": None,
        "mindmap_error_for": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _clear_documents() -> None:
    st.session_state.vector_store = None
    st.session_state.indexed_files = []
    st.session_state.units_by_file = {}
    st.session_state.chunk_count = 0
    st.session_state.chat_history = []
    st.session_state.latest_previews = []
    st.session_state.upload_errors = []
    st.session_state.pending_question = None
    st.session_state.summary_cache = {}
    st.session_state.mindmap_cache = {}
    st.session_state.active_summary_key = None
    st.session_state.mindmap_error_for = None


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
        "Get cited answers, structured summaries, or a visual mind map.</div>",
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


@st.dialog("Source citation")
def _show_citation_dialog(citation: CitationItem, show_highlight: bool) -> None:
    st.markdown(f"**{citation.source_file}** — {citation.location}")
    st.caption(f"Similarity score: {citation.score:.2f}")
    sentences = citation.evidence_sentences if show_highlight else []
    st.markdown(
        highlight_evidence_html(citation.chunk_text, sentences),
        unsafe_allow_html=True,
    )


def _render_citation_chips(turn_idx: int, response: RagResponse, is_latest: bool) -> None:
    citations = build_citation_items(response)
    if not citations:
        return

    visible, overflow = split_citation_chips(citations, max_visible=MAX_VISIBLE_CHIPS)
    st.caption("Sources (click a chip to view passage):")

    cols = st.columns(len(visible) + (1 if overflow else 0))
    for chip_idx, citation in enumerate(visible):
        if cols[chip_idx].button(
            citation.label,
            key=f"cite_{turn_idx}_{chip_idx}",
            use_container_width=True,
        ):
            _show_citation_dialog(citation, show_highlight=is_latest)

    if overflow:
        with cols[-1].popover(f"+{len(overflow)} more", use_container_width=True):
            for offset, citation in enumerate(overflow, start=len(visible)):
                if st.button(
                    citation.label,
                    key=f"cite_{turn_idx}_{offset}",
                    use_container_width=True,
                ):
                    _show_citation_dialog(citation, show_highlight=is_latest)


def _render_assistant_turn(
    idx: int,
    entry: dict,
    is_latest: bool,
    show_debug: bool,
) -> None:
    response: RagResponse = entry["response"]
    if response.from_documents:
        st.success(response.label)
        st.markdown(response.answer)
        _render_citation_chips(idx, response, is_latest=is_latest)
    else:
        st.warning(format_not_found_detail(response))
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
    bundle = index_uploaded_bundle(
        file_pairs,
        embedder=get_embedder(),
        progress_callback=lambda pct, msg: progress_bar.progress(pct, text=msg),
    )
    progress_bar.empty()

    if bundle.errors:
        st.session_state.upload_errors = bundle.errors
    if bundle.vector_store is None:
        return False

    st.session_state.vector_store = bundle.vector_store
    st.session_state.indexed_files = bundle.indexed_files
    st.session_state.units_by_file = bundle.units_by_file
    st.session_state.chunk_count = bundle.chunk_count
    st.session_state.latest_previews = []
    st.session_state.summary_cache = {}
    st.session_state.mindmap_cache = {}
    st.session_state.active_summary_key = None
    return True


def _process_question(question: str, sidebar_key: str) -> None:
    """Run summary routing, grounded RAG, or Gemini fallback, storing in session_state."""
    st.session_state.latest_previews = []
    st.session_state.upload_errors = []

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

    previews = []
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
        for warning in format_glued_page_warnings(st.session_state.units_by_file):
            st.warning(warning)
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
            _render_assistant_turn(idx, entry, is_latest=is_latest, show_debug=show_debug)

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


def _render_summary_tab(sidebar_key: str) -> None:
    units_by_file: dict = st.session_state.units_by_file
    if not units_by_file:
        st.info("No documents indexed yet. Upload up to 3 files using the + button in the Chat tab first.")
        return

    selected_file = st.selectbox("Document", options=list(units_by_file.keys()), key="summary_file")
    units = units_by_file[selected_file]
    for warning in format_glued_page_warnings({selected_file: units}):
        st.warning(warning)
    min_num, max_num, noun = get_document_bounds(units)

    col_scope, col_style = st.columns(2)
    scope_choice = col_scope.radio(
        "Scope",
        options=["Whole document", f"Specific {noun} range"],
        horizontal=True,
        key="summary_scope",
    )
    style = col_style.radio(
        "Style",
        options=["Short", "Detailed"],
        horizontal=True,
        format_func=lambda s: "Short (5–7 bullets)" if s == "Short" else "Detailed (by section)",
        key="summary_style",
    )

    scope = "whole" if scope_choice == "Whole document" else "range"
    start_num: int | None = None
    end_num: int | None = None
    if scope == "range":
        c_start, c_end = st.columns(2)
        start_num = int(
            c_start.number_input(
                f"Start {noun[:-1]} (available {min_num}–{max_num})",
                min_value=1,
                value=min_num,
                step=1,
                key="summary_start",
            )
        )
        end_num = int(
            c_end.number_input(
                f"End {noun[:-1]} (available {min_num}–{max_num})",
                min_value=1,
                value=max_num,
                step=1,
                key="summary_end",
            )
        )

    cache_key = make_summary_cache_key(selected_file, scope, start_num, end_num, style)
    if st.button("Summarize", type="primary"):
        if cache_key in st.session_state.summary_cache:
            st.session_state.active_summary_key = cache_key
        else:
            with st.status("Preparing summary...", expanded=True) as status:
                try:
                    api_key = resolve_session_api_key(sidebar_key)
                    client = GeminiClient(api_key=api_key)
                    result = summarize_document(
                        units,
                        llm_client=client,
                        scope=scope,
                        start_num=start_num,
                        end_num=end_num,
                        style=style,
                        status_callback=lambda msg: status.update(label=msg, state="running"),
                    )
                    st.session_state.summary_cache[cache_key] = result
                    st.session_state.active_summary_key = cache_key
                    status.update(label="Summary ready!", state="complete", expanded=False)
                except (SummaryRangeError, RagError, ValueError) as exc:
                    status.update(label="Could not create summary", state="error", expanded=False)
                    st.error(redact_secrets(str(exc)))
                except Exception:
                    status.update(label="Could not create summary", state="error", expanded=False)
                    st.error("An unexpected error occurred while summarizing. Please try again.")

    result: SummaryResult | None = st.session_state.summary_cache.get(cache_key)
    if result is not None:
        st.caption(
            f"Based on {result.covered_units_count} of {result.total_units_count} {result.unit_noun} "
            f"({result.scope_label} · {result.style})"
        )
        if result.sampling_note:
            st.info(result.sampling_note)

        st.markdown(format_single_file_chip_html(result.source_file), unsafe_allow_html=True)
        with st.expander(f"Covered {result.unit_noun} ({len(result.covered_locations)})", expanded=False):
            st.write(", ".join(result.covered_locations))

        st.markdown(result.markdown)


def _render_mindmap_tab(sidebar_key: str) -> None:
    units_by_file: dict = st.session_state.units_by_file
    if not units_by_file:
        st.info("No documents indexed yet. Upload up to 3 files using the + button in the Chat tab first.")
        return

    col_doc, col_layout = st.columns(2)
    selected_file = col_doc.selectbox("Document", options=list(units_by_file.keys()), key="mindmap_file")
    layout_choice = col_layout.radio(
        "Layout",
        options=["Mind map", "Flowchart"],
        horizontal=True,
        key="mindmap_layout",
    )
    layout_mode = "mindmap" if layout_choice == "Mind map" else "flowchart"

    existing_summary = find_cached_entry_for_file(st.session_state.summary_cache, selected_file)
    default_summary_key = make_summary_cache_key(selected_file, "whole", None, None, "Short")
    target_key = existing_summary[0] if existing_summary else default_summary_key

    clicked_create = st.button("Create", type="primary", key="mindmap_create")
    clicked_retry = (
        st.button("Retry", key="mindmap_retry")
        if st.session_state.get("mindmap_error_for") == selected_file
        else False
    )

    if clicked_create or clicked_retry:
        if target_key not in st.session_state.mindmap_cache or clicked_retry:
            with st.status("Creating mind map...", expanded=True) as status:
                try:
                    api_key = resolve_session_api_key(sidebar_key)
                    client = GeminiClient(api_key=api_key)

                    summary_result = st.session_state.summary_cache.get(target_key)
                    if summary_result is None:
                        summary_result = summarize_document(
                            units_by_file[selected_file],
                            llm_client=client,
                            scope="whole",
                            style="Short",
                            status_callback=lambda msg: status.update(label=msg, state="running"),
                        )
                        st.session_state.summary_cache[target_key] = summary_result

                    tree = generate_mindmap(
                        summary_result.markdown,
                        document_title=selected_file,
                        llm_client=client,
                        status_callback=lambda msg: status.update(label=msg, state="running"),
                    )
                    st.session_state.mindmap_cache[target_key] = tree
                    st.session_state["mindmap_error_for"] = None
                    status.update(label="Mind map ready!", state="complete", expanded=False)
                except (MindMapParseError, SummaryRangeError, RagError, ValueError) as exc:
                    st.session_state["mindmap_error_for"] = selected_file
                    status.update(label="Could not create mind map", state="error", expanded=False)
                    st.error(redact_secrets(str(exc)))
                except Exception:
                    st.session_state["mindmap_error_for"] = selected_file
                    status.update(label="Could not create mind map", state="error", expanded=False)
                    st.error("An unexpected error occurred while creating the mind map. Please retry.")

    cached_mindmap = find_cached_entry_for_file(st.session_state.mindmap_cache, selected_file)
    if cached_mindmap is not None:
        _, tree = cached_mindmap
        st.caption(MINDMAP_LEGEND)
        st.graphviz_chart(mindmap_to_dot(tree, layout=layout_mode), width="stretch")

        outline_md = mindmap_to_markdown(tree)
        with st.expander("Text version (nested bullets)", expanded=False):
            st.markdown(outline_md)

        st.download_button(
            "Download as Markdown",
            data=outline_md,
            file_name=f"{Path(selected_file).stem}_mindmap.md",
            mime="text/markdown",
        )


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
        _render_summary_tab(sidebar_key)
    with tab_mindmap:
        _render_mindmap_tab(sidebar_key)


if __name__ == "__main__":
    main()
