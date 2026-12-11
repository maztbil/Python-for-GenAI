import os

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

if api_key and not api_key.startswith("sk-cs4-"):
    openai_client = OpenAI(api_key=api_key)
    collection_name = "ai_knowledge_base"

    def embed(texts: list[str]) -> list[list[float]]:
        response = openai_client.embeddings.create(model="text-embedding-3-small", input=texts)
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]

else:
    from sentence_transformers import SentenceTransformer

    # Keep MiniLM vectors out of collections indexed with OpenAI embeddings.
    collection_name = "ai_knowledge_base_minilm"
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    try:
        local_model = SentenceTransformer(model_name, local_files_only=True)
    except OSError:
        local_model = SentenceTransformer(model_name)

    def embed(texts: list[str]) -> list[list[float]]:
        return local_model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        ).tolist()


# --- Persistent client (saves to disk) ---
client = chromadb.PersistentClient(path="data/chroma_db")

# Get or create a collection
collection = client.get_or_create_collection(
    name=collection_name,
    metadata={"hnsw:space": "cosine"},  # cosine similarity
)

# --- Add documents with pre-computed embeddings ---
documents = [
    "RAG connects LLMs to external knowledge bases at inference time.",
    "Fine-tuning adapts model weights using task-specific training data.",
    "Prompt engineering guides LLM outputs without any model training.",
    "Vector databases index embeddings for fast similarity search.",
    "Agents use LLMs to plan and execute multi-step tasks with tools.",
]
ids = [f"doc_{i}" for i in range(len(documents))]
metadatas = [{"category": "technique", "index": i} for i in range(len(documents))]
embeddings = embed(documents)

collection.upsert(
    ids=ids,
    documents=documents,
    embeddings=embeddings,
    metadatas=metadatas,
)
print(f"Collection size:{collection.count()}")

# --- Query ---
query = "how do I add knowledge to an LLM without retraining?"
q_embed = embed([query])[0]

results = collection.query(
    query_embeddings=[q_embed],
    n_results=3,
    include=["documents", "distances", "metadatas"],
)

print("\nTop results:")
for doc, dist, meta in zip(
    results["documents"][0],
    results["distances"][0],
    results["metadatas"][0],
):
    print(f"  [{dist:.4f}]{doc}")
    print(f"          category:{meta['category']}")
