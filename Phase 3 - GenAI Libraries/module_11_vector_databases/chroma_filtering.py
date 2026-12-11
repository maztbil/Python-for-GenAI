from chroma_demo import collection, embed, q_embed

# Filter by metadata before similarity ranking
results_filtered = collection.query(
    query_embeddings=[q_embed],
    n_results=3,
    where={"category": {"$eq": "technique"}},  # pre-filter
    include=["documents", "distances"],
)

print("Filtered:", results_filtered["documents"][0])

# Update a document
collection.update(
    ids=["doc_0"],
    documents=["RAG retrieves external documents and injects them into the LLM context."],
    embeddings=embed(["RAG retrieves external documents and injects them into the LLM context."]),
)

# Delete a document
collection.delete(ids=["doc_4"])
print(f"After delete, count:{collection.count()}")
