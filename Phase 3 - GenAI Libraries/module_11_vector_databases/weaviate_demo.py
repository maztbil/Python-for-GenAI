import os

import weaviate
import weaviate.classes as wvc
from dotenv import load_dotenv
from openai import OpenAI
from weaviate.classes.query import Filter
from weaviate.exceptions import InsufficientPermissionsError
from weaviate.util import generate_uuid5


def run_demo(client):
    api_key = os.getenv("OPENAI_API_KEY")
    use_openai = api_key and not api_key.startswith("sk-cs4-")
    name = "GuideAIDocument" if use_openai else "GuideAIDocumentMiniLM"

    try:
        if not client.collections.exists(name):
            client.collections.create(
                name=name,
                properties=[
                    wvc.config.Property(name=key, data_type=wvc.config.DataType.TEXT)
                    for key in ("text", "source", "category")
                ],
                vector_config=wvc.config.Configure.Vectors.self_provided(),
            )
    except InsufficientPermissionsError:
        raise SystemExit(
            f"Weaviate denied access to collection {name} (HTTP 403). "
            "Use a WEAVIATE_API_KEY with permission to read the collection "
            "and create it when needed. The demo also needs permission to "
            "create, read, and update its objects."
        ) from None

    if use_openai:
        openai_client = OpenAI(api_key=api_key)

        def embed(texts: list[str]) -> list[list[float]]:
            response = openai_client.embeddings.create(model="text-embedding-3-small", input=texts)
            return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]

    else:
        from sentence_transformers import SentenceTransformer

        model_name = "sentence-transformers/all-MiniLM-L6-v2"
        try:
            local_model = SentenceTransformer(model_name, local_files_only=True)
        except OSError:
            local_model = SentenceTransformer(model_name)

        def embed(texts: list[str]) -> list[list[float]]:
            return local_model.encode(
                texts, normalize_embeddings=True, show_progress_bar=False
            ).tolist()

    collection = client.collections.use(name)
    documents = [
        {
            "text": "RAG supplies relevant external knowledge to language models.",
            "category": "ai",
            "source": "guide",
        },
        {"text": "Vector indexes find nearby embeddings.", "category": "ai", "source": "guide"},
        {"text": "Kenya grows Arabica coffee.", "category": "coffee", "source": "guide"},
    ]
    vectors = embed([doc["text"] for doc in documents])
    for document, vector in zip(documents, vectors, strict=True):
        uuid = generate_uuid5(document)
        operation = (
            collection.data.replace if collection.data.exists(uuid) else collection.data.insert
        )
        operation(uuid=uuid, properties=document, vector=vector)

    query = "external knowledge for LLMs"
    vector = embed([query])[0]
    result = collection.query.near_vector(near_vector=vector, limit=3)
    print("Dense:", [obj.properties["text"] for obj in result.objects])
    result = collection.query.hybrid(query=query, vector=vector, alpha=0.5, limit=3)
    print("Hybrid:", [obj.properties["text"] for obj in result.objects])
    result = collection.query.near_vector(
        near_vector=vector,
        limit=3,
        filters=Filter.by_property("category").equal("ai"),
    )
    print("Filtered:", [obj.properties["text"] for obj in result.objects])


def main():
    load_dotenv()
    if os.getenv("WEAVIATE_URL") and os.getenv("WEAVIATE_API_KEY"):
        client = weaviate.connect_to_weaviate_cloud(
            cluster_url=os.environ["WEAVIATE_URL"],
            auth_credentials=wvc.init.Auth.api_key(os.environ["WEAVIATE_API_KEY"]),
        )
    elif os.getenv("WEAVIATE_LOCAL") == "1":
        client = weaviate.connect_to_local()
    else:
        print("Configure WEAVIATE_URL and WEAVIATE_API_KEY, or set WEAVIATE_LOCAL=1.")
        return
    with client:
        run_demo(client)


if __name__ == "__main__":
    main()
