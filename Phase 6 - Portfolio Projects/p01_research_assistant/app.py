# app.py
import os
import tempfile
from pathlib import Path

import streamlit as st
from src.citations import extract_cited_sources, format_sources_for_display
from src.generator import stream_answer
from src.indexer import ResearchIndex, EMBED_MODEL, CHROMA_DIR
from src.retriever import Retriever

st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🔬",
    layout="wide",
)


# ── Cached resources ──────────────────────────────────────────────────────────
@st.cache_resource
def get_index() -> ResearchIndex:
    return ResearchIndex(persist_dir=CHROMA_DIR)


@st.cache_resource
def get_retriever(_index: ResearchIndex) -> Retriever:
    return Retriever(_index)


try:
    index = get_index()
    retriever = get_retriever(index)
except Exception as exc:
    st.error(f"Initialization failed ({type(exc).__name__}). Check VOYAGE_API_KEY and ChromaDB.")
    st.stop()

# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploader_version" not in st.session_state:
    st.session_state.uploader_version = 0
if "source_filter" not in st.session_state:
    st.session_state.source_filter = []

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🔬 Research Assistant")
    st.caption("Upload documents, ask questions, get cited answers.")

    st.subheader("Upload Documents")
    uploaded = st.file_uploader(
        "PDF, TXT, or MD files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        key=f"upload_{st.session_state.uploader_version}",
        help="Documents are chunked, embedded, and stored persistently.",
    )

    if uploaded:
        for file in uploaded:
            if not index.is_indexed(file.name):
                with st.spinner(f"Indexing{file.name}…"):
                    suffix = Path(file.name).suffix
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(file.getvalue())
                        tmp_path = tmp.name
                    try:
                        n = index.add_file(tmp_path, source_name=file.name)
                        if n:
                            st.success(f"✓ {file.name}: {n} chunks indexed")
                        else:
                            st.warning(f"{file.name}: no new extractable text. Scanned PDFs may need OCR.")
                    except Exception as e:
                        st.error(f"Failed to index {file.name} ({type(e).__name__}). Check Voyage API key, quota, model, and file contents.")
                    finally:
                        os.unlink(tmp_path)
            else:
                st.info(f"Already indexed:{file.name}")

    indexed_sources = index.indexed_sources()
    if indexed_sources:
        st.subheader("Indexed Documents")
        for src in indexed_sources:
            col1, col2 = st.columns([4, 1])
            col1.caption(f"📄{src}")
            if col2.button("✕", key=f"del_{src}", help=f"Remove{src}"):
                n = index.remove_file(src)
                st.success(f"Removed {n} chunks for {src}")
                st.session_state.uploader_version += 1
                st.session_state.source_filter = []
                st.session_state.messages = []
                st.rerun()
        st.subheader("Filter Sources")
        st.session_state.source_filter = st.multiselect(
            "Search only these documents",
            options=indexed_sources,
            default=[],
            help="Leave empty to search all documents.",
        )

    st.divider()
    with st.expander("Settings"):
        model = os.getenv("ANTHROPIC_MODEL") or "claude-opus-5"
        st.caption(f"LLM: {model}")
        st.caption(f"Embedding: {EMBED_MODEL}")
        k = st.slider("Chunks to retrieve", 3, 10, 6)
        min_score = st.slider("Min relevance score", 0.1, 0.9, 0.25, step=0.05)
        show_chunks = st.checkbox("Show retrieved chunks", value=False)

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

# ── Main chat area ────────────────────────────────────────────────────────────
st.title("AI Research Assistant")

if not indexed_sources:
    st.info("👈 Upload one or more documents in the sidebar to get started.")
else:
    st.caption(
        f"Searching across **{len(indexed_sources)}** document(s) ·{index.total_chunks:,} total chunks"
    )
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.markdown(msg["sources"])

if question := st.chat_input("Ask a research question…", disabled=not indexed_sources):
    with st.chat_message("user"):
        st.markdown(question)

    try:
        source_filter = st.session_state.source_filter or None
        with st.spinner("Retrieving relevant sources..."):
            chunks = retriever.retrieve(question, k=k, source_filter=source_filter, min_score=min_score)

        if show_chunks:
            with st.expander(f"🔍 Retrieved {len(chunks)} chunk(s)"):
                for i, c in enumerate(chunks, 1):
                    st.markdown(f"**[Source {i}]** `{c.source}` p. {c.page} · score {c.score:.3f}")
                    st.caption(c.text[:300])
                    st.divider()

        src_text = ""
        with st.chat_message("assistant"):
            if not chunks:
                full_text = "Tidak ditemukan informasi yang relevan pada dokumen dengan ambang relevansi saat ini."
                st.markdown(full_text)
            else:
                history = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages[-6:]
                ]
                full_text = st.write_stream(
                    stream_answer(question=question, chunks=chunks, history=history, model=model)
                )
                if not isinstance(full_text, str) or not full_text.strip():
                    raise RuntimeError("Empty LLM response")
                cited = extract_cited_sources(full_text, chunks)
                src_text = format_sources_for_display(cited)
                if src_text:
                    st.markdown(src_text)

        st.session_state.messages.extend([
            {"role": "user", "content": question},
            {"role": "assistant", "content": full_text, "sources": src_text},
        ])
    except Exception as exc:
        st.error(f"Request failed ({type(exc).__name__}). Check Voyage AI and LLMSRelay credentials, quota, model and connection.")
        st.info("The failed request was not added to conversation history. Please try again.")
