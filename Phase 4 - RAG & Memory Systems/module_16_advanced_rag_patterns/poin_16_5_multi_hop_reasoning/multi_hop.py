import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

if not __package__:
    # Add the Phase 4 directory for direct script execution.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from module_15_rag_fundamentals.retrieval import RAGRetriever, RetrievedChunk  # noqa: E402

load_dotenv()
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])


def extract_follow_up_queries(
    original_question: str,
    retrieved_context: str,
    answer_so_far: str,
) -> list[str]:
    """
    After a first retrieval round, ask the LLM if additional queries
    are needed to fully answer the question.
    """
    response = client.chat.completions.create(
        model="gpt-4o",
        max_tokens=256,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": """Analyse whether the retrieved context fully answers the question.
If additional information is needed, return follow-up search queries.

Return JSON:
{"needs_more": true|false, "follow_up_queries": ["query1", "query2"]}""",
            },
            {
                "role": "user",
                "content": f"""Original question:{original_question}

Retrieved context:
{retrieved_context}

Partial answer:{answer_so_far}

Does the context fully answer the question? If not, what else needs to be retrieved?""",
            },
        ],
    )
    return json.loads(response.choices[0].message.content)


def multi_hop_rag(
    question: str,
    retriever: "RAGRetriever",
    max_hops: int = 3,
    k_per_hop: int = 3,
) -> dict:
    """
    Multi-hop RAG: iteratively retrieve and check if more context is needed.

    Hop 1: Retrieve for original question
    Hop 2+: Use LLM to decide if more retrieval is needed and what to search for
    """
    all_chunks: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    queries_used = [question]

    for hop in range(max_hops):
        current_query = queries_used[-1]
        new_chunks = retriever.retrieve(current_query, k=k_per_hop)

        for chunk in new_chunks:
            chunk_id = f"{chunk.doc_id}_{chunk.chunk_index}"
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                all_chunks.append(chunk)

        if hop == max_hops - 1:
            break  # last hop - skip follow-up check
        # Check if we need another hop
        context_so_far = "\n\n".join(c.text for c in all_chunks)
        check = extract_follow_up_queries(
            original_question=question,
            retrieved_context=context_so_far[:2000],  # truncate for the check
            answer_so_far="[not yet generated]",
        )

        if not check.get("needs_more") or not check.get("follow_up_queries"):
            break

        next_query = check["follow_up_queries"][0]
        queries_used.append(next_query)
        print(f"  Hop{hop + 2}: searching for '{next_query}'")

    return {
        "chunks": all_chunks,
        "hops": len(queries_used),
        "queries_used": queries_used,
    }
