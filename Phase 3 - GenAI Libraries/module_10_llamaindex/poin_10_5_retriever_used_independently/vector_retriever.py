import os

from dotenv import load_dotenv
from llama_index.core import Document, VectorStoreIndex
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.embeddings.openai import OpenAIEmbedding

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if api_key and not api_key.startswith("sk-cs4-"):
    embed_model = OpenAIEmbedding(model="text-embedding-3-small", api_key=api_key)
else:
    from huggingface_hub.constants import HF_HUB_CACHE
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    embed_model = HuggingFaceEmbedding(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        cache_folder=HF_HUB_CACHE,
    )

documents = [
    Document(
        text="ChromaDB is an open-source embedding database with a simple Python API.",
        metadata={"tag": "vector-db"},
    ),
    Document(
        text="Pinecone is a managed vector database designed for production workloads.",
        metadata={"tag": "vector-db"},
    ),
    Document(
        text="FAISS is a library by Meta for efficient similarity search on dense vectors.",
        metadata={"tag": "vector-search"},
    ),
    Document(
        text="pgvector adds vector similarity search to PostgreSQL.", metadata={"tag": "vector-db"}
    ),
    Document(
        text="Weaviate is an open-source vector database with a GraphQL API.",
        metadata={"tag": "vector-db"},
    ),
]

index = VectorStoreIndex.from_documents(documents, embed_model=embed_model)
retriever = VectorIndexRetriever(index=index, similarity_top_k=3)

# Retrieve without synthesising an answer
nodes = retriever.retrieve("open source vector databases")

print("Retrieved nodes:")
for node in nodes:
    print(f"  [{node.score:.4f}]{node.text}")
    print(f"          tag:{node.metadata.get('tag')}")
