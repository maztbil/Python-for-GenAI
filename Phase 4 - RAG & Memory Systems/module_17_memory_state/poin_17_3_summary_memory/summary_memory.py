import os
import sys
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

if not __package__:
    # Add the Phase 4 directory for direct script execution.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from module_17_memory_state.poin_17_2_window_memory.window_memory import Message  # noqa: E402

load_dotenv()
client = Anthropic(
    api_key=os.environ["ANTHROPIC_API_KEY"],
    base_url="https://api.llmsrelay.com",
)


class SummaryMemory:
    """
    Maintains a sliding window of recent messages plus a compressed
    summary of older context. When the window overflows, the oldest
    turns are summarised and appended to the running summary.
    """

    def __init__(self, max_recent_turns: int = 6, summary_model: str = "claude-opus-5"):
        self.max_recent = max_recent_turns
        self.summary_model = summary_model
        self._recent: list[Message] = []
        self._summary: str = ""

    def add(self, role: str, content: str) -> None:
        self._recent.append(Message(role=role, content=content))

        if len(self._recent) > self.max_recent * 2:
            # Compress the oldest half
            to_compress = self._recent[: self.max_recent]
            self._recent = self._recent[self.max_recent :]
            self._summary = self._compress(to_compress)

    def _compress(self, messages: list[Message]) -> str:
        """Summarise a list of messages into a single paragraph."""
        formatted = "\n".join(f"{m.role.upper()}:{m.content}" for m in messages)
        new_summary_prompt = f"""Summarise this conversation segment concisely (2-3 sentences).
Preserve key facts, decisions, and user preferences. Omit pleasantries.

{f"Previous summary:{self._summary}" if self._summary else ""}

Conversation segment:
{formatted}"""

        response = client.messages.create(
            model=self.summary_model,
            max_tokens=256,
            messages=[{"role": "user", "content": new_summary_prompt}],
        )
        return response.content[0].text.strip()

    def get_messages(self, system_prompt: str = "") -> list[dict]:
        """Build API message list with summary prepended to system."""
        result = []
        effective_system = system_prompt
        if self._summary:
            effective_system += f"\n\nConversation summary so far:\n{self._summary}"

        if effective_system:
            result.append({"role": "system", "content": effective_system.strip()})

        result.extend({"role": m.role, "content": m.content} for m in self._recent)
        return result

    def stats(self) -> dict:
        return {
            "recent_messages": len(self._recent),
            "summary_chars": len(self._summary),
            "has_summary": bool(self._summary),
        }
