# rag_chat_app.py
import os
from uuid import uuid4

import anthropic
import chromadb
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

st.set_page_config(page_title="RAG Chat", page_icon="📚", layout="wide")
st.title("📚 Chat with Your Documents")


# ── Clients ───────────────────────────────────────────────────────────────────
@st.cache_resource
def get_clients():
    return (
        anthropic.Anthropic(
            api_key=os.environ["ANTHROPIC_API_KEY"],
            base_url="https://api.llmsrelay.com",
        ),
        OpenAI(api_key=os.environ["OPENAI_API_KEY"]),
    )


@st.cache_resource
def get_vector_store():
    return chromadb.Client()


ant_client, oai_client = get_clients()
store = get_vector_store()

# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
if "doc_counter" not in st.session_state:
    st.session_state.doc_counter = 0
if "collection_name" not in st.session_state:
    st.session_state.collection_name = f"upload_{uuid4().hex}"
collection = store.get_or_create_collection(
    st.session_state.collection_name, metadata={"hnsw:space": "cosine"}
)


# ── Helpers ───────────────────────────────────────────────────────────────────
def chunk_text(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        start += size - overlap
    return chunks


def embed(texts: list[str]) -> list[list[float]]:
    resp = oai_client.embeddings.create(model="text-embedding-3-small", input=texts)
    return [e.embedding for e in sorted(resp.data, key=lambda x: x.index)]


def index_document(text: str, filename: str) -> int:
    chunks = chunk_text(text)
    if not chunks:
        return 0
    embeddings = embed(chunks)
    doc_id = f"doc_{st.session_state.doc_counter}"
    st.session_state.doc_counter += 1

    collection.add(
        ids=[f"{doc_id}_chunk_{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=embeddings,
        metadatas=[{"filename": filename, "chunk": i} for i in range(len(chunks))],
    )
    return len(chunks)


def retrieve(query: str, k: int = 4) -> list[str]:
    if collection.count() == 0:
        return []
    q_emb = embed([query])[0]
    results = collection.query(
        query_embeddings=[q_emb],
        n_results=min(k, collection.count()),
        include=["documents", "metadatas"],
    )
    return results["documents"][0]


# ── Sidebar: file upload ──────────────────────────────────────────────────────
with st.sidebar:
    st.header("Upload Documents")
    uploaded = st.file_uploader(
        "Upload .txt or .md files",
        type=["txt", "md"],
        accept_multiple_files=True,
    )

    if uploaded:
        for file in uploaded:
            if file.name not in st.session_state.indexed_files:
                with st.spinner(f"Indexing{file.name}..."):
                    text = file.read().decode("utf-8", errors="ignore")
                    n = index_document(text, file.name)
                    st.session_state.indexed_files.append(file.name)
                    st.success(f"{file.name}:{n} chunks indexed")

    if st.session_state.indexed_files:
        st.subheader("Indexed files")
        for f in st.session_state.indexed_files:
            st.caption(f"✓{f}")

    st.divider()
    k = st.slider("Chunks to retrieve", 1, 8, 4)
    show_src = st.checkbox("Show retrieved context", value=False)

    if st.button("Clear all"):
        store.delete_collection(st.session_state.collection_name)
        st.session_state.messages = []
        st.session_state.indexed_files = []
        st.session_state.doc_counter = 0
        st.rerun()

# ── Main chat ─────────────────────────────────────────────────────────────────
col_chat, col_context = st.columns([3, 1]) if show_src else (st.container(), None)

with col_chat:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if user_input := st.chat_input("Ask about your documents..."):
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # Retrieve context
        chunks = retrieve(user_input, k=k)
        context = "\n\n---\n\n".join(chunks) if chunks else "No documents indexed yet."

        if show_src and col_context:
            with col_context:
                st.subheader("Retrieved context")
                for i, chunk in enumerate(chunks, 1):
                    with st.expander(f"Chunk{i}"):
                        st.caption(chunk[:300])

        system = f"""Answer the user's question using ONLY the context below.
If the context does not contain the answer, say so clearly.

Context:
{context}"""

        with st.chat_message("assistant"):
            with ant_client.messages.stream(
                model="claude-opus-5",
                max_tokens=1024,
                system=system,
                messages=st.session_state.messages,
            ) as stream:
                reply = st.write_stream(stream.text_stream)

        st.session_state.messages.append({"role": "assistant", "content": reply})
