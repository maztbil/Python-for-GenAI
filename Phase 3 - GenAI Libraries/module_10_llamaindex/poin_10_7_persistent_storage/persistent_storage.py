import os

from dotenv import load_dotenv
from llama_index.core import (
    Document,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise SystemExit("Set OPENAI_API_KEY in .env before running this example.")

if api_key.startswith("sk-cs4-"):
    from huggingface_hub.constants import HF_HUB_CACHE
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from llama_index.llms.anthropic import Anthropic

    llm = Anthropic(
        model="claude-sonnet-5",
        api_key=api_key,
        base_url="https://api.llmsrelay.com",
        max_tokens=512,
    )
    embed_model = HuggingFaceEmbedding(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        cache_folder=HF_HUB_CACHE,
    )
else:
    llm = OpenAI(model="gpt-4o", api_key=api_key)
    embed_model = OpenAIEmbedding(model="text-embedding-3-small", api_key=api_key)

PERSIST_DIR = "data/llama_index_store"

# Build and save index
documents = [
    Document(text="LlamaIndex persists indexes to disk as JSON files."),
    Document(text="Loading a persisted index avoids re-embedding on every run."),
]

index = VectorStoreIndex.from_documents(documents, embed_model=embed_model)
index.storage_context.persist(persist_dir=PERSIST_DIR)
print(f"Index saved to {PERSIST_DIR}")

# Load the saved document embeddings and use the same model for the query.
storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
loaded_index = load_index_from_storage(storage_context, embed_model=embed_model)

query_engine = loaded_index.as_query_engine(llm=llm)
response = query_engine.query("How does LlamaIndex handle persistence?")
print("After reload:", response)
