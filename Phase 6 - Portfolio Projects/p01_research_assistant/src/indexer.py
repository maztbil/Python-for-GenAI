# src/indexer.py
import os
from pathlib import Path
from hashlib import sha256

import chromadb
from dotenv import load_dotenv
import voyageai
from src.ingestion import ingest_file

load_dotenv()

EMBED_MODEL = os.getenv("VOYAGE_EMBEDDING_MODEL", "voyage-3.5-lite")
CHROMA_DIR = str(Path(__file__).resolve().parents[1] / "data" / "chroma_db")
COLLECTION_NAME = "research_voyage_" + sha256(EMBED_MODEL.encode()).hexdigest()[:12]


def get_embed_client() -> voyageai.Client:
    key = os.getenv("VOYAGE_API_KEY")
    if not key:
        raise ValueError("VOYAGE_API_KEY is missing from the environment.")
    return voyageai.Client(api_key=key)


def embed_texts(
    texts: list[str], client: voyageai.Client, input_type: str = "document"
) -> list[list[float]]:
    """Embed documents or queries using the same model, in batches of 100."""
    embeddings: list[list[float]] = []
    for i in range(0, len(texts), 100):
        batch = texts[i : i + 100]
        resp = client.embed(texts=batch, model=EMBED_MODEL, input_type=input_type)
        if len(resp.embeddings) != len(batch):
            raise RuntimeError("Embedding response length mismatch.")
        embeddings.extend(resp.embeddings)
    return embeddings


class ResearchIndex:
    """Manages a persistent ChromaDB collection for the research assistant."""

    def __init__(self, persist_dir: str = CHROMA_DIR):
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self._chroma = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._chroma.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )
        self._embed_client = get_embed_client()

    def embed_query(self, query: str) -> list[float]:
        return embed_texts([query], self._embed_client, input_type="query")[0]

    def indexed_sources(self) -> list[str]:
        """Return list of unique source filenames in the index."""
        if self._collection.count() == 0:
            return []
        results = self._collection.get(include=["metadatas"])
        return sorted({m["source"] for m in results["metadatas"]})

    def is_indexed(self, filename: str) -> bool:
        return filename in self.indexed_sources()

    def add_file(
        self, path: str, chunk_size: int = 800, overlap: int = 100, source_name: str | None = None
    ) -> int:
        """Ingest, embed, and index a file. Returns number of chunks added."""
        chunks = ingest_file(path, chunk_size=chunk_size, overlap=overlap, source_name=source_name)
        if not chunks:
            return 0

        # Skip chunks already in the index
        existing_ids = set(self._collection.get(include=[])["ids"])
        new_chunks = [c for c in chunks if c.doc_id not in existing_ids]
        if not new_chunks:
            return 0

        texts = [c.text for c in new_chunks]
        embeddings = embed_texts(texts, self._embed_client)
        ids = [c.doc_id for c in new_chunks]
        metadatas = [
            {
                "source": c.source,
                "page": c.page or 0,
                "chunk_index": c.chunk_index,
                "char_start": c.char_start,
                "char_end": c.char_end,
            }
            for c in new_chunks
        ]

        self._collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(new_chunks)

    def remove_file(self, filename: str) -> int:
        """Remove all chunks for a given source file."""
        results = self._collection.get(
            where={"source": {"$eq": filename}},
            include=[],
        )
        if results["ids"]:
            self._collection.delete(ids=results["ids"])
        return len(results["ids"])

    @property
    def total_chunks(self) -> int:
        return self._collection.count()
