# Correct use of @st.cache_resource and @st.cache_data
from hashlib import sha256

import chromadb
import streamlit as st
from openai import OpenAI


# @st.cache_resource: for objects that are NOT serialisable
# (API clients, DB connections, loaded models)
# Created once per server process, shared across all sessions.
@st.cache_resource
def get_vector_store(persist_dir: str = "data/chroma_cache"):
    client = chromadb.PersistentClient(path=persist_dir)
    return client.get_or_create_collection("docs", metadata={"hnsw:space": "cosine"})


# @st.cache_data: for serialisable data (DataFrames, dicts, lists)
# Cached per unique set of arguments, per session
@st.cache_data(ttl=3600)  # expire after 1 hour
def load_benchmark_results(filepath: str) -> list[dict]:
    import json

    with open(filepath) as f:
        return json.load(f)


# Progress indicators for long operations
def index_with_progress(texts: list[str], filenames: list[str]) -> None:
    if len(texts) != len(filenames):
        raise ValueError("Each document needs a filename.")
    store = get_vector_store()
    client = OpenAI()
    progress = st.progress(0, text="Indexing documents...")
    status = st.empty()

    for i, (text, name) in enumerate(zip(texts, filenames)):
        status.caption(f"Processing {name}...")
        resp = client.embeddings.create(model="text-embedding-3-small", input=[text])
        store.upsert(
            ids=[sha256(f"{name}\0{text}".encode()).hexdigest()],
            documents=[text],
            embeddings=[resp.data[0].embedding],
            metadatas=[{"source": name}],
        )
        progress.progress((i + 1) / len(texts), text=f"Indexed {i + 1}/{len(texts)}")

    progress.empty()
    status.empty()
    st.success(f"Indexed{len(texts)} documents.")
