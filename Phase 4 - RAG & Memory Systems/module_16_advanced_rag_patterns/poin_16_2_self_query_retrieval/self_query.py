
import json
import os
from typing import Any

from dotenv import load_dotenv
from openai import AuthenticationError, OpenAI
from pydantic import BaseModel, Field

# ==========================================
# 1. CONFIGURATION
# ==========================================

load_dotenv()

api_key = os.environ["OPENAI_API_KEY"]
uses_relay = api_key.startswith("sk-cs4-")

default_base_url = (
    "https://api.llmsrelay.com/v1"
    if uses_relay
    else "https://api.openai.com/v1"
)

default_model = (
    "claude-opus-5"
    if uses_relay
    else "gpt-4o"
)

client = OpenAI(
    api_key=api_key,
    base_url=os.getenv("OPENAI_BASE_URL") or default_base_url,
)

model = os.getenv("OPENAI_MODEL") or default_model


# ==========================================
# 2. PYDANTIC SCHEMA
# ==========================================

class MetadataFilter(BaseModel):
    field: str = Field(
        description="Metadata field name to filter on"
    )

    operator: str = Field(
        description="Comparison operator: eq, ne, gt, gte, lt, lte, in"
    )

    value: Any = Field(
        description="Value to compare against"
    )


class ParsedQuery(BaseModel):
    semantic_query: str = Field(
        description="The core semantic search query, stripped of filter conditions"
    )

    filters: list[MetadataFilter] = Field(
        description="Metadata filters to apply before semantic search"
    )

    explanation: str = Field(
        description="Brief explanation of what was extracted"
    )


# ==========================================
# 3. SELF QUERY PARSER
# ==========================================

def self_query_parse(
    natural_language_query: str,
    available_metadata_fields: dict[str, str],
) -> ParsedQuery:
    """
    Parse a natural language query into a
    semantic query and metadata filters.
    """

    fields_desc = "\n".join(
        f"  - {name}: {desc}"
        for name, desc in available_metadata_fields.items()
    )

    system_prompt = f"""
You parse natural language queries into structured search queries.
Extract the core semantic intent and any metadata filters.

Available metadata fields:
{fields_desc}

Return ONLY a valid JSON object.
Do not include markdown, code fences, or additional text.
Use only the available metadata fields.
Preserve the correct data types of metadata values.
Publication year must be an integer.
The "in" operator must use a list of values.

Return JSON matching this schema:
{{
    "semantic_query": "string",
    "filters": [
        {{
            "field": "field_name",
            "operator": "eq|ne|gt|gte|lt|lte|in",
            "value": "<value>"
        }}
    ],
    "explanation": "string"
}}

If no filters are found, return an empty filters list.
"""

    request_params = {
        "model": model,
        "max_tokens": 2048,
        "temperature": 0,
        "messages": [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": natural_language_query,
            },
        ],
    }

    # Enable JSON mode for the official OpenAI endpoint
    if (
        not uses_relay
        and str(client.base_url).rstrip("/")
        == "https://api.openai.com/v1"
    ):
        request_params["response_format"] = {
            "type": "json_object"
        }

    # Send request to LLM
    response = client.chat.completions.create(
        **request_params
    )

    # Check API response
    if not response.choices:
        raise ValueError(
            "API tidak mengembalikan choices."
        )

    choice = response.choices[0]
    content = choice.message.content

    # Debug API response
    print("Model:", model)
    print("Finish reason:", choice.finish_reason)
    print("Raw response:", repr(content))

    # Check truncated response
    if choice.finish_reason == "length":
        raise ValueError(
            "Respons model terpotong karena batas token."
        )

    # Check empty response
    if not content or not content.strip():
        raise ValueError(
            "LLM mengembalikan respons kosong."
        )

    content = content.strip()

    # Remove Markdown JSON code fences
    if content.startswith("```"):
        lines = content.splitlines()

        if lines[-1].strip() == "```":
            content = "\n".join(
                lines[1:-1]
            ).strip()

    # Parse JSON response
    try:
        data = json.loads(content)

    except json.JSONDecodeError as e:
        raise ValueError(
            f"Respons LLM bukan JSON valid: {content}"
        ) from e

    # Validate JSON structure using Pydantic
    parsed = ParsedQuery.model_validate(data)

    # Valid metadata operators
    valid_operators = {
        "eq",
        "ne",
        "gt",
        "gte",
        "lt",
        "lte",
        "in",
    }

    # Validate metadata filters
    for f in parsed.filters:

        if f.field not in available_metadata_fields:
            raise ValueError(
                f"Metadata tidak valid: {f.field}"
            )

        if f.operator not in valid_operators:
            raise ValueError(
                f"Operator tidak valid: {f.operator}"
            )

        if f.operator == "in" and (
            not isinstance(f.value, list) or not f.value
        ):
            raise ValueError(
                "Operator 'in' membutuhkan list yang tidak kosong."
            )

    return parsed


# ==========================================
# 4. CONVERT FILTERS TO CHROMADB
# ==========================================

def apply_filters_to_chroma(
    filters: list[MetadataFilter],
) -> dict | None:
    """
    Convert ParsedQuery filters to ChromaDB
    where clause.
    """

    if not filters:
        return None

    op_map = {
        "eq": "$eq",
        "ne": "$ne",
        "gt": "$gt",
        "gte": "$gte",
        "lt": "$lt",
        "lte": "$lte",
        "in": "$in",
    }

    # Single metadata filter
    if len(filters) == 1:
        f = filters[0]

        return {
            f.field: {
                op_map[f.operator]: f.value
            }
        }

    # Multiple metadata filters
    return {
        "$and": [
            {
                f.field: {
                    op_map[f.operator]: f.value
                }
            }
            for f in filters
        ]
    }


# ==========================================
# 5. AVAILABLE METADATA FIELDS
# ==========================================

METADATA_FIELDS = {
    "category": (
        "Document category: tutorial, reference, "
        "case_study, benchmark"
    ),

    "year": (
        "Publication year as integer (e.g. 2024)"
    ),

    "language": (
        "Programming language: python, javascript, "
        "rust, etc."
    ),

    "difficulty": (
        "Content difficulty: beginner, intermediate, "
        "advanced"
    ),
}


# ==========================================
# 6. EXAMPLE QUERIES
# ==========================================

queries = [
    "Find Python tutorials about RAG from 2024",

    "Advanced benchmarks comparing LLM retrieval methods",

    "Beginner-friendly introduction to vector databases",
]


# ==========================================
# 7. MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    print("=" * 60)
    print("SELF QUERY RETRIEVAL")
    print("=" * 60)

    print(f"Model     : {model}")
    print(f"Base URL  : {client.base_url}")
    print(f"Uses Relay: {uses_relay}")
    print()

    for index, query in enumerate(queries, start=1):

        print("=" * 60)
        print(f"QUERY {index}")
        print("=" * 60)

        try:
            parsed = self_query_parse(
                query,
                METADATA_FIELDS,
            )

            chroma_filter = apply_filters_to_chroma(
                parsed.filters
            )

            print()
            print(f"Query       : {query}")
            print(f"Semantic    : {parsed.semantic_query}")
            print(f"Chroma filter: {chroma_filter}")
            print(f"Explanation : {parsed.explanation}")
            print()

        except AuthenticationError:
            raise SystemExit(
                "Kunci API ditolak (401). "
                "Periksa OPENAI_API_KEY dan OPENAI_BASE_URL."
            ) from None

        except Exception as e:
            print()
            print(f"Query : {query}")
            print(f"Error : {type(e).__name__}")
            print(f"Detail: {e}")
            print()

    print("=" * 60)
    print("SELF QUERY RETRIEVAL TEST FINISHED")
    print("=" * 60)
