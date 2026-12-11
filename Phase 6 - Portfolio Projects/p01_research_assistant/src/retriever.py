# src/retriever.py
from dataclasses import dataclass

from src.indexer import ResearchIndex


@dataclass
class RetrievedChunk:
    text: str
    source: str
    page: int
    chunk_index: int
    score: float


class Retriever:
    """Semantic search over the ResearchIndex."""

    def __init__(self, index: "ResearchIndex"):
        self._index = index

    def _embed(self, text: str) -> list[float]:
        return self._index.embed_query(text)

    def retrieve(
        self,
        query: str,
        k: int = 6,
        source_filter: list[str] | None = None,
        min_score: float = 0.25,
    ) -> list[RetrievedChunk]:
        """Return top-k relevant chunks, optionally filtered by source filename."""
        if self._index.total_chunks == 0:
            return []

        where = {"source": {"$in": source_filter}} if source_filter else None
        available = (
            len(self._index._collection.get(where=where, include=[])["ids"])
            if where else self._index.total_chunks
        )
        if available == 0 or k <= 0:
            return []
        q_emb = self._embed(query)
        n = min(k * 2, available)  # over-fetch then filter

        query_kwargs: dict = {
            "query_embeddings": [q_emb],
            "n_results": n,
            "include": ["documents", "distances", "metadatas"],
        }
        if where:
            query_kwargs["where"] = where

        results = self._index._collection.query(**query_kwargs)
        chunks = []

        for text, dist, meta in zip(
            results["documents"][0],
            results["distances"][0],
            results["metadatas"][0],
        ):
            score = round(max(-1.0, min(1.0, 1.0 - dist)), 4)  # cosine similarity
            if score >= min_score:
                chunks.append(
                    RetrievedChunk(
                        text=text,
                        source=meta["source"],
                        page=meta.get("page", 0),
                        chunk_index=meta.get("chunk_index", 0),
                        score=score,
                    )
                )

        return sorted(chunks, key=lambda c: c.score, reverse=True)[:k]
