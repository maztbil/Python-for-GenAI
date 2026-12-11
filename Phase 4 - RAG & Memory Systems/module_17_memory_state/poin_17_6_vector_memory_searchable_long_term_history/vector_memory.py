
import time
import uuid
from typing import Optional

import chromadb
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2


# ==========================================
# 1. LOCAL EMBEDDING MODEL
# ==========================================

embedding_model = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])


def embed(texts: list[str]) -> list[list[float]]:
    embeddings = embedding_model(texts)

    return [list(map(float, e)) for e in embeddings]


# ==========================================
# 2. VECTOR MEMORY
# ==========================================

class VectorMemory:
    """
    Stores conversation turns as embeddings.
    Retrieves semantically relevant past turns.
    """

    def __init__(
        self,
        session_id: str,
        persist_dir: str = "data/vector_memory_local",
    ):
        self.session_id = session_id

        chroma = chromadb.PersistentClient(
            path=persist_dir
        )

        self._collection = chroma.get_or_create_collection(
            name=f"memory_{session_id.replace('-', '_')}",
            metadata={"hnsw:space": "cosine"},
        )

    def add_turn(
        self,
        role: str,
        content: str,
    ) -> None:
        """Embed and store a single message turn."""

        embedding = embed([content])[0]

        self._collection.add(
            ids=[str(uuid.uuid4())],
            documents=[content],
            embeddings=[embedding],
            metadatas=[
                {
                    "role": role,
                    "session": self.session_id,
                    "timestamp": time.time(),
                }
            ],
        )

    def recall(
        self,
        query: str,
        k: int = 5,
        role_filter: Optional[str] = None,
    ) -> list[dict]:
        """Return the most relevant past turns."""

        n = min(k, self._collection.count())

        if n <= 0:
            return []

        q_embedding = embed([query])[0]

        where = (
            {"role": {"$eq": role_filter}}
            if role_filter
            else None
        )

        kwargs: dict = {
            "query_embeddings": [q_embedding],
            "n_results": n,
            "include": [
                "documents",
                "metadatas",
                "distances",
            ],
        }

        if where:
            kwargs["where"] = where

        results = self._collection.query(**kwargs)

        return [
            {
                "content": doc,
                "role": meta["role"],
                "timestamp": meta["timestamp"],
                "relevance": round(1 - dist / 2, 4),
            }
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )
        ]

    def get_relevant_context(
        self,
        current_query: str,
        k: int = 4,
    ) -> str:
        """Format recalled memories as LLM context."""

        memories = self.recall(
            current_query,
            k=k,
        )

        if not memories:
            return ""

        memories.sort(
            key=lambda m: m["timestamp"]
        )

        lines = ["Relevant conversation history:"]

        for m in memories:
            lines.append(
                f"{m['role'].upper()}: "
                f"{m['content'][:120]}"
            )

        return "\n".join(lines)

    @property
    def size(self) -> int:
        return self._collection.count()


# ==========================================
# 3. MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    print("=" * 60)
    print("VECTOR MEMORY - LONG TERM HISTORY")
    print("=" * 60)

    print("Embedding model : all-MiniLM-L6-v2")
    print("Embedding mode  : Local CPU")
    print("Vector database : ChromaDB")
    print("API required    : No")
    print()

    vm = VectorMemory(
        "session_test_001",
        persist_dir="data/vector_memory_demo_local",
    )

    # Simulate a long conversation
    turns = [
        (
            "user",
            "I'm building a RAG system. What vector database should I use?",
        ),
        (
            "assistant",
            "For development, start with ChromaDB. For production, consider Pinecone or Weaviate.",
        ),
        (
            "user",
            "What embedding model do you recommend?",
        ),
        (
            "assistant",
            "text-embedding-3-small from OpenAI is a great balance of quality and cost.",
        ),
        (
            "user",
            "How should I chunk my documents?",
        ),
        (
            "assistant",
            "Use RecursiveCharacterTextSplitter with chunk_size=512 and overlap=64 for most cases.",
        ),
        (
            "user",
            "What LLM should I use for generation?",
        ),
        (
            "assistant",
            "Claude Sonnet 4.5 or GPT-4o are both excellent for RAG generation tasks.",
        ),
        (
            "user",
            "I'm worried about hallucination.",
        ),
        (
            "assistant",
            "Add a faithfulness score check after generation using LLM-as-judge.",
        ),
    ]

    try:

        # Prevent duplicate demo conversations
        if vm.size == 0:
            print("Storing conversation history...\n")

            for index, (role, content) in enumerate(
                turns,
                start=1,
            ):
                vm.add_turn(role, content)

                print(
                    f"[{index}/{len(turns)}] "
                    f"Stored {role} message"
                )

        else:
            print("Existing memory loaded.")

        print(f"\nStored {vm.size} turns\n")

        # New user query
        new_query = (
            "Remind me what you said about vector databases?"
        )

        print("=" * 60)
        print("MEMORY RETRIEVAL")
        print("=" * 60)

        print(f"Query: {new_query}\n")

        context = vm.get_relevant_context(
            new_query,
            k=3,
        )

        print(context)

        # Show relevance scores
        print("\n" + "=" * 60)
        print("RELEVANCE SCORES")
        print("=" * 60)

        memories = vm.recall(
            new_query,
            k=3,
        )

        for index, memory in enumerate(
            memories,
            start=1,
        ):
            print(f"\nResult {index}")
            print(f"Role      : {memory['role']}")
            print(f"Content   : {memory['content']}")
            print(f"Relevance : {memory['relevance']}")

        print("\n" + "=" * 60)
        print("VECTOR MEMORY TEST FINISHED")
        print("=" * 60)

    except KeyboardInterrupt:
        print("\nVector memory interrupted.")
        raise SystemExit(130) from None
    except Exception as e:
        print(f"\nError : {type(e).__name__}")
        print(f"Detail: {e}")
        raise SystemExit(1) from None
