import json
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv
from openai import AuthenticationError, OpenAI

load_dotenv()
api_key = os.environ["OPENAI_API_KEY"]
uses_relay = api_key.startswith("sk-cs4-")
relay_base_url = "https://api.llmsrelay.com/v1"
default_base_url = relay_base_url if uses_relay else "https://api.openai.com/v1"
base_url = os.getenv("OPENAI_BASE_URL") or default_base_url
model = os.getenv("OPENAI_MODEL") or ("claude-opus-5" if uses_relay else "gpt-4o-mini")
client = OpenAI(api_key=api_key, base_url=base_url)


@dataclass
class Entity:
    name: str
    type: str  # PERSON, ORG, PRODUCT, CONCEPT, etc.
    attributes: dict = field(default_factory=dict)

    def update(self, new_attributes: dict) -> None:
        self.attributes.update(new_attributes)

    def to_context_string(self) -> str:
        if not self.attributes:
            return f"{self.name} ({self.type})"
        attrs = "; ".join(f"{k}:{v}" for k, v in self.attributes.items())
        return f"{self.name} ({self.type}) -{attrs}"


class EntityMemory:
    """
    Extracts entities from conversation turns and maintains
    a structured fact store. Injects relevant entity facts
    into context before each LLM call.
    """

    def __init__(self):
        self._entities: dict[str, Entity] = {}

    def extract_and_update(self, text: str, role: str) -> list[str]:
        """Extract entities from a message and update the store."""
        request_options = {}
        if base_url.rstrip("/") != relay_base_url:
            request_options["response_format"] = {"type": "json_object"}

        response = client.chat.completions.create(
            model=model,
            max_tokens=512,
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": """Extract entities and their attributes from this text.
Return only a valid JSON object:
{
  "entities": [
    {"name": "string", "type": "PERSON|ORG|PRODUCT|CONCEPT|PLACE", "attributes": {"key": "value"}}
  ]
}
Only include entities with at least one concrete attribute.""",
                },
                {"role": "user", "content": text},
            ],
            **request_options,
        )

        content = response.choices[0].message.content if response.choices else None
        if not content:
            return []
        content = content.strip()
        if content.startswith("```") and content.endswith("```"):
            content = "\n".join(content.splitlines()[1:-1])

        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            return []
        if not isinstance(data, dict):
            return []

        updated = []
        for raw in data.get("entities", []):
            name = raw.get("name", "").strip()
            if not name:
                continue

            if name in self._entities:
                self._entities[name].update(raw.get("attributes", {}))
            else:
                self._entities[name] = Entity(
                    name=name,
                    type=raw.get("type", "UNKNOWN"),
                    attributes=raw.get("attributes", {}),
                )
            updated.append(name)

        return updated

    def get_relevant_context(self, text: str) -> str:
        """Return entity facts for entities mentioned in the text."""
        if not self._entities:
            return ""

        mentioned = [name for name in self._entities if name.lower() in text.lower()]

        if not mentioned:
            return ""

        lines = ["Known context:"]
        for name in mentioned:
            lines.append(f"  •{self._entities[name].to_context_string()}")

        return "\n".join(lines)

    def get_all_entities(self) -> list[Entity]:
        return list(self._entities.values())


if __name__ == "__main__":
    em = EntityMemory()
    messages = [
        "I'm working with Alice Chen, our ML engineer. She's been building a RAG system using LangChain and ChromaDB.",
        "Alice Chen prefers to use Claude for generation and text-embedding-3-small for embeddings.",
        "Our company, DataFlow AI, is a 12-person startup focused on enterprise RAG solutions.",
    ]

    for msg in messages:
        try:
            updated = em.extract_and_update(msg, role="user")
        except AuthenticationError:
            raise SystemExit(
                "Kunci API ditolak (401). Periksa OPENAI_API_KEY dan OPENAI_BASE_URL."
            ) from None
        print(f"Updated entities:{updated}")

    query = "What does Alice Chen use for embeddings at DataFlow AI?"
    context = em.get_relevant_context(query)
    print(f"\nEntity context for query:\n{context}")
