import os

from anthropic import Anthropic
from dotenv import load_dotenv
from openai import OpenAI

if __package__:
    from .fixed_char_chunking import Chunk, fixed_char_chunk
    from .indexing import RAGIndexer, embed_texts
    from .prompt_builder import RAGPromptBuilder
    from .recursive_chunking import recursive_split
    from .reranking import retrieve_and_rerank
    from .retrieval import RAGRetriever
    from .sentence_chunking import sentence_chunk
else:
    from fixed_char_chunking import Chunk, fixed_char_chunk
    from indexing import RAGIndexer, embed_texts
    from prompt_builder import RAGPromptBuilder
    from recursive_chunking import recursive_split
    from reranking import retrieve_and_rerank
    from retrieval import RAGRetriever
    from sentence_chunking import sentence_chunk

load_dotenv()

openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
anthropic_client = Anthropic(
    api_key=os.environ["ANTHROPIC_API_KEY"],
    base_url="https://api.llmsrelay.com",
)


class RAGPipeline:
    """
    Complete RAG pipeline: index → retrieve → rerank → generate.
    """

    def __init__(
        self,
        indexer: "RAGIndexer",
        retriever: "RAGRetriever",
        use_reranking: bool = False,
        first_pass_k: int = 10,
        final_k: int = 3,
    ):
        self.indexer = indexer
        self.retriever = retriever
        self.prompt_builder = RAGPromptBuilder()
        self.use_reranking = use_reranking
        self.first_pass_k = first_pass_k
        self.final_k = final_k

    def add_documents(
        self,
        texts: list[str],
        doc_ids: list[str],
        strategy: str = "recursive",
        **chunk_kwargs,
    ) -> None:
        """Chunk, embed, and index a list of documents."""
        all_chunks: list[Chunk] = []
        for text, doc_id in zip(texts, doc_ids):
            if strategy == "fixed":
                chunks = fixed_char_chunk(text, doc_id, **chunk_kwargs)
            elif strategy == "sentence":
                chunks = sentence_chunk(text, doc_id, **chunk_kwargs)
            else:
                chunks = recursive_split(text, doc_id, **chunk_kwargs)
            all_chunks.extend(chunks)

        self.indexer.index_chunks(all_chunks)

    def query(
        self,
        question: str,
        metadata_filter: dict | None = None,
        model: str = "claude-opus-5",
    ) -> dict:
        """Full RAG query: retrieve → (rerank) → generate → return."""

        # 1. Retrieve
        if self.use_reranking:
            chunks = retrieve_and_rerank(
                question,
                self.retriever,
                first_pass_k=self.first_pass_k,
                final_k=self.final_k,
                metadata_filter=metadata_filter,
            )
        else:
            chunks = self.retriever.retrieve(
                question, k=self.final_k, metadata_filter=metadata_filter
            )

        # 2. Build prompt
        system, user = self.prompt_builder.build(question, chunks)

        # 3. Generate
        if "claude" in model:
            response = anthropic_client.messages.create(
                model=model,
                max_tokens=1024,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            answer = response.content[0].text
        else:
            response = openai_client.chat.completions.create(
                model=model,
                max_tokens=1024,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            answer = response.choices[0].message.content

        return {
            "question": question,
            "answer": answer,
            "sources": [{"doc_id": c.doc_id, "text": c.text, "score": c.score} for c in chunks],
            "chunks_used": len(chunks),
        }


if __name__ == "__main__":
    collection_name = "guide_rag_demo"
    embed = embed_texts
    if os.environ["OPENAI_API_KEY"].startswith("sk-cs4-"):
        from sentence_transformers import SentenceTransformer

        collection_name = "guide_rag_demo_minilm"
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
        try:
            local_model = SentenceTransformer(model_name, local_files_only=True)
        except OSError:
            local_model = SentenceTransformer(model_name)

        def embed_locally(texts: list[str]) -> list[list[float]]:
            return local_model.encode(
                texts, normalize_embeddings=True, show_progress_bar=False
            ).tolist()

        embed = embed_locally

    indexer = RAGIndexer(collection_name, embed=embed)
    retriever = RAGRetriever(indexer._collection, embed=embed)
    pipeline = RAGPipeline(indexer, retriever)
    pipeline.add_documents(
        [
            "RAG retrieves relevant documents and includes their contents in the model prompt.",
            "Chunking splits documents into passages that can be embedded and retrieved.",
        ],
        ["rag_architecture", "chunking"],
    )
    print(pipeline.query("How does RAG use external knowledge?"))
