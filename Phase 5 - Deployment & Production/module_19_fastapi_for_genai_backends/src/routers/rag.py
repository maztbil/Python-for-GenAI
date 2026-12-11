# src/routers/rag.py
import time
from hashlib import sha256
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from src.middleware.rate_limit import rate_limit_dep

router = APIRouter(dependencies=[Depends(rate_limit_dep)])


class RAGRequest(BaseModel):
    query: str = Field(..., min_length=1)
    collection_name: str = Field(default="default")
    k: int = Field(default=5, ge=1, le=20)
    model: str = Field(default="claude-opus-5")
    metadata_filter: Optional[dict] = None


class RAGResponse(BaseModel):
    answer: str
    sources: list[dict]
    chunks_used: int
    latency_ms: float


@router.post("/rag/query", response_model=RAGResponse)
async def rag_query(request: RAGRequest, req: Request) -> RAGResponse:
    start = time.perf_counter()
    client = req.app.state.anthropic
    oai = req.app.state.openai
    if client is None or oai is None:
        raise HTTPException(status_code=503, detail="Configure both provider API keys for RAG.")

    # 1. Embed query
    emb_resp = await oai.embeddings.create(
        model="text-embedding-3-small",
        input=[request.query],
    )
    q_vector = emb_resp.data[0].embedding

    # 2. Retrieve from ChromaDB (stored in app state)
    collection = getattr(req.app.state, "chroma_collections", {}).get(request.collection_name)
    if collection is None:
        raise HTTPException(
            status_code=404,
            detail=f"Collection '{request.collection_name}' not found.",
        )

    query_kwargs: dict = {
        "query_embeddings": [q_vector],
        "n_results": min(request.k, collection.count()),
        "include": ["documents", "distances", "metadatas"],
    }
    if request.metadata_filter:
        query_kwargs["where"] = request.metadata_filter

    results = collection.query(**query_kwargs)
    chunks = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    if not chunks:
        return RAGResponse(
            answer="No relevant documents found.",
            sources=[],
            chunks_used=0,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
        )

    # 3. Build context
    context = "\n\n---\n\n".join(
        f"[Source:{m.get('source', 'unknown')}]\n{chunk}" for chunk, m in zip(chunks, metas)
    )

    # 4. Generate
    response = await client.messages.create(
        model=request.model,
        max_tokens=1024,
        system="""Answer the question using ONLY the provided context.
If the context is insufficient, say so clearly. Do not hallucinate.""",
        messages=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion:{request.query}"}],
    )

    sources = [
        {"text": chunk[:100], "score": round(1 - dist / 2, 4), **meta}
        for chunk, dist, meta in zip(chunks, dists, metas)
    ]

    return RAGResponse(
        answer=response.content[0].text,
        sources=sources,
        chunks_used=len(chunks),
        latency_ms=round((time.perf_counter() - start) * 1000, 2),
    )


@router.post("/rag/index")
async def index_documents(req: Request, body: dict) -> dict:
    """
    Index documents into a named collection.
    Body: {"collection_name": str, "documents": [{"text": str, "metadata": dict}]}
    """
    collection_name = body.get("collection_name", "default")
    documents = body.get("documents", [])

    if not documents:
        raise HTTPException(status_code=400, detail="No documents provided.")

    # Lazy-init ChromaDB collections in app state
    if not hasattr(req.app.state, "chroma_collections"):
        import chromadb

        req.app.state.chroma_client = chromadb.Client()
        req.app.state.chroma_collections = {}

    if collection_name not in req.app.state.chroma_collections:
        req.app.state.chroma_collections[collection_name] = (
            req.app.state.chroma_client.get_or_create_collection(
                collection_name, metadata={"hnsw:space": "cosine"}
            )
        )

    col = req.app.state.chroma_collections[collection_name]
    oai = req.app.state.openai
    if oai is None:
        raise HTTPException(status_code=503, detail="Configure OPENAI_API_KEY for indexing.")
    texts = [d["text"] for d in documents]
    metas = [{"source": "api", **d.get("metadata", {})} for d in documents]

    # Embed in batch
    emb_resp = await oai.embeddings.create(model="text-embedding-3-small", input=texts)
    embeddings = [e.embedding for e in sorted(emb_resp.data, key=lambda x: x.index)]

    col.upsert(
        ids=[sha256(f"{i}:{text}".encode()).hexdigest() for i, text in enumerate(texts)],
        documents=texts,
        embeddings=embeddings,
        metadatas=metas,
    )

    return {"indexed": len(documents), "collection": collection_name, "total": col.count()}
