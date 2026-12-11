
# performance_patterns.py
import os
import json
import time
from pathlib import Path
from hashlib import sha256

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Performance Patterns",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ Streamlit Performance Patterns")
st.caption(
    "Demonstration of caching, document indexing, "
    "and progress indicators."
)

EMBEDDING_MODEL = os.getenv(
    "VOYAGE_EMBEDDING_MODEL",
    "voyage-3.5-lite",
)

PERSIST_DIR = str(
    Path(__file__).resolve().parent
    / "data"
    / "chroma_cache"
)


# ── Cache Resource: Vector Database ───────────────────────────
@st.cache_resource
def get_vector_store(persist_dir: str = PERSIST_DIR):
    import chromadb

    client = chromadb.PersistentClient(
        path=persist_dir
    )

    return client.get_or_create_collection(
        name="docs_voyage",
        metadata={"hnsw:space": "cosine"},
    )


# ── Cache Resource: API Client ────────────────────────────────
@st.cache_resource
def get_embedding_client():
    import voyageai

    return voyageai.Client(
        api_key=os.environ["VOYAGE_API_KEY"]
    )


# ── Cache Data: Benchmark Results ─────────────────────────────
@st.cache_data(ttl=3600)
def load_benchmark_results(file_content: bytes):
    return json.loads(
        file_content.decode("utf-8-sig")
    )


# ── Cache Data: Document Embedding ────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False)
def embed_text(text: str, model: str):
    client = get_embedding_client()

    response = client.embed(
        texts=[text],
        model=model,
        input_type="document",
    )

    return response.embeddings[0]


# ── Document Indexing with Progress ───────────────────────────
def index_with_progress(
    texts: list[str],
    filenames: list[str],
):
    if len(texts) != len(filenames):
        raise ValueError(
            "Each document needs a filename."
        )

    if not texts:
        return

    store = get_vector_store()

    progress = st.progress(
        0,
        text="Indexing documents...",
    )

    status = st.empty()

    start_time = time.perf_counter()
    indexed = 0

    try:
        for i, (text, name) in enumerate(
            zip(texts, filenames)
        ):
            status.caption(
                f"Processing {name}..."
            )

            embedding = embed_text(
                text,
                EMBEDDING_MODEL,
            )

            document_id = sha256(
                f"{EMBEDDING_MODEL}\0{name}\0{text}".encode()
            ).hexdigest()

            store.upsert(
                ids=[document_id],
                documents=[text],
                embeddings=[embedding],
                metadatas=[{"source": name}],
            )

            indexed += 1

            progress.progress(
                (i + 1) / len(texts),
                text=f"Indexed {i + 1}/{len(texts)}",
            )

        elapsed = time.perf_counter() - start_time

        st.success(
            f"Successfully indexed {indexed} documents."
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Indexed Documents",
            indexed,
        )

        col2.metric(
            "Processing Time",
            f"{elapsed:.3f} seconds",
        )

        col3.metric(
            "Total Stored Documents",
            store.count(),
        )

    except Exception as e:
        st.error(
            f"Indexing failed: {type(e).__name__}"
        )
        st.warning(
            f"{indexed} documents processed before failure."
        )
        st.info(
            "Check the Voyage API key, quota, "
            "model, and internet connection."
        )

    finally:
        progress.empty()
        status.empty()


# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.header("System Information")

    st.write("**Framework:** Streamlit")
    st.write("**Vector Database:** ChromaDB")
    st.write("**Embedding Provider:** Voyage AI")
    st.write(f"**Model:** {EMBEDDING_MODEL}")
    st.write("**Cache TTL:** 3600 seconds")

    if os.getenv("VOYAGE_API_KEY"):
        st.success("Voyage API key configured")
    else:
        st.error("Voyage API key not found")

    st.divider()

    st.header("Performance Features")

    st.markdown("""
    - Resource caching
    - Data caching
    - Embedding caching
    - Persistent vector database
    - Progress indicators
    """)


# ── Main Tabs ─────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "Document Indexing",
    "Cache Benchmark",
    "Benchmark Results",
])


# ── Tab 1: Document Indexing ───────────────────────────────────
with tab1:
    st.subheader("Upload Documents")

    uploaded_files = st.file_uploader(
        "Upload TXT or Markdown documents",
        type=["txt", "md"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        st.write(
            f"{len(uploaded_files)} files uploaded."
        )

        if st.button(
            "Start Indexing",
            type="primary",
        ):
            if not os.getenv("VOYAGE_API_KEY"):
                st.error(
                    "VOYAGE_API_KEY is missing in .env"
                )
            else:
                texts = []
                filenames = []

                for file in uploaded_files:
                    text = file.getvalue().decode(
                        "utf-8",
                        errors="ignore",
                    ).strip()

                    if not text:
                        st.warning(
                            f"{file.name} is empty."
                        )
                        continue

                    texts.append(text)
                    filenames.append(file.name)

                if texts:
                    index_with_progress(
                        texts,
                        filenames,
                    )
                else:
                    st.warning(
                        "No valid documents to index."
                    )

    else:
        st.info(
            "Upload documents to begin indexing."
        )


# ── Tab 2: Cache Benchmark ─────────────────────────────────────
with tab2:
    st.subheader("Embedding Cache Performance")

    st.write(
        "Compare the first embedding call "
        "with a repeated cached call."
    )

    test_text = st.text_area(
        "Text for benchmark",
        value=(
            "SEGO is an AI-based food calorie "
            "estimation application."
        ),
        height=120,
    )

    if st.button("Run Cache Benchmark"):
        if not os.getenv("VOYAGE_API_KEY"):
            st.error("Voyage API key not found.")

        elif not test_text.strip():
            st.warning("Please enter some text.")

        else:
            try:
                with st.spinner(
                    "Running cache benchmark..."
                ):
                    # First call
                    start = time.perf_counter()

                    embedding = embed_text(
                        test_text,
                        EMBEDDING_MODEL,
                    )

                    first_time = (
                        time.perf_counter() - start
                    )

                    # Repeated call
                    start = time.perf_counter()

                    embed_text(
                        test_text,
                        EMBEDDING_MODEL,
                    )

                    cached_time = (
                        time.perf_counter() - start
                    )

                speedup = (
                    first_time / cached_time
                    if cached_time > 0
                    else 0
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "First Call",
                    f"{first_time:.6f} s",
                )

                col2.metric(
                    "Repeated Call",
                    f"{cached_time:.6f} s",
                )

                col3.metric(
                    "Measured Speedup",
                    f"{speedup:.2f}x",
                )

                st.success(
                    "Benchmark completed successfully."
                )

                st.write(
                    "Embedding dimension:",
                    len(embedding),
                )

                st.caption(
                    "The first call may already be cached "
                    "if this text was processed previously. "
                    "Use new text to test an uncached call."
                )

            except Exception as e:
                st.error(
                    f"Benchmark failed: "
                    f"{type(e).__name__}"
                )


# ── Tab 3: Benchmark Results ───────────────────────────────────
with tab3:
    st.subheader("Load Benchmark Results")

    benchmark_file = st.file_uploader(
        "Upload benchmark JSON file",
        type=["json"],
        key="benchmark_json",
    )

    if benchmark_file:
        try:
            results = load_benchmark_results(
                benchmark_file.getvalue()
            )

            st.success(
                "Benchmark results loaded."
            )

            st.json(results)

        except Exception:
            st.error("Invalid JSON file.")

    else:
        st.info(
            "Upload a JSON file to test "
            "the cached data loader."
        )
