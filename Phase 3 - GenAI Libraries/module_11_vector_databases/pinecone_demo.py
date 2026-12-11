# pip install pinecone
import os

from dotenv import load_dotenv
from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec

load_dotenv()
pinecone_api_key = os.getenv("PINECONE_API_KEY")
if not pinecone_api_key:
    raise SystemExit("Configure PINECONE_API_KEY to run the Pinecone demo.")

embedding_api_key = os.getenv("OPENAI_API_KEY")
if embedding_api_key and not embedding_api_key.startswith("sk-cs4-"):
    openai_client = OpenAI(api_key=embedding_api_key)
    index_name = "ai-knowledge-base"

    def embed(texts: list[str]) -> list[list[float]]:
        response = openai_client.embeddings.create(model="text-embedding-3-small", input=texts)
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]

else:
    from sentence_transformers import SentenceTransformer

    index_name = "ai-knowledge-base-minilm"
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    try:
        local_model = SentenceTransformer(model_name, local_files_only=True)
    except OSError:
        local_model = SentenceTransformer(model_name)

    def embed(texts: list[str]) -> list[list[float]]:
        return local_model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        ).tolist()


documents = [
    {"id": "d1", "text": "RAG connects LLMs to external knowledge bases."},
    {"id": "d2", "text": "Fine-tuning updates model weights on task-specific data."},
    {"id": "d3", "text": "ChromaDB is an open-source local vector database."},
]
document_embeddings = embed([doc["text"] for doc in documents])
vectors = [
    {
        "id": doc["id"],
        "values": embedding,
        "metadata": {"text": doc["text"], "source": "guide"},
    }
    for doc, embedding in zip(documents, document_embeddings, strict=True)
]


# --- Connect to Pinecone ---
pc = Pinecone(api_key=pinecone_api_key)

# Create index if it doesn't exist
if index_name not in pc.list_indexes().names():
    pc.create_index(
        name=index_name,
        dimension=len(document_embeddings[0]),
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )

index = pc.Index(index_name)

# --- Upsert vectors ---
index.upsert(vectors=vectors)
print(index.describe_index_stats())

# --- Query ---
q_vector = embed(["how to add external knowledge to an LLM?"])[0]
results = index.query(
    vector=q_vector,
    top_k=3,
    include_metadata=True,
)

for match in results["matches"]:
    print(f"[{match['score']:.4f}]{match['metadata']['text']}")

# --- Metadata filter ---
filtered = index.query(
    vector=q_vector,
    top_k=3,
    filter={"source": {"$eq": "guide"}},
    include_metadata=True,
)
print("Filtered:", [match["metadata"]["text"] for match in filtered["matches"]])
