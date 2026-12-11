# backend/agent.py
import operator
import os
from typing import Annotated, TypedDict

import anthropic
from backend.tools import TOOL_FUNCTIONS, TOOL_SCHEMAS
from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

load_dotenv()

SYSTEM_PROMPT = """You are a study assistant with access to calculator, python_repl, web_search, get_datetime, and save_note.

Use tools whenever they will improve accuracy:
- calculator: for any math
- python_repl: for numeric Python expressions
- web_search: for matching entries in the sample documentation catalog
- get_datetime: when the current time is needed
- save_note: to record important findings mid-task

Verify numerical results with the calculator, then give a clear final answer."""

MAX_ITERATIONS = 15


class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    iteration: int
    session_id: str
    model: str


def make_agent(model: str = "claude-opus-5") -> tuple:
    """Build and compile the LangGraph ReAct agent. Returns (app, checkpointer)."""

    client = anthropic.Anthropic(
        api_key=os.environ["ANTHROPIC_API_KEY"],
        base_url="https://api.llmsrelay.com",
        timeout=120.0,
        max_retries=2,
    )

    # ── Nodes ─────────────────────────────────────────────────────────────────

    def llm_node(state: AgentState) -> dict:
        """Call Claude with tool definitions."""
        response = client.messages.create(
            model=state.get("model", model),
            max_tokens=2048,
            stream=False,
            system=SYSTEM_PROMPT,
            tools=[
                {
                    "name": tool["function"]["name"],
                    "description": tool["function"]["description"],
                    "input_schema": tool["function"]["parameters"],
                }
                for tool in TOOL_SCHEMAS
            ],
            messages=[{"role": m["role"], "content": m["content"]} for m in state["messages"]],
        )

        # Convert to a unified message format
        content_blocks = []
        for block in response.content:
            if block.type == "text":
                content_blocks.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                content_blocks.append(
                    {
                        "type": "tool_use",
                        "id": block.id,
                        "name": block.name,
                        "input": block.input,
                    }
                )

        return {
            "messages": [{"role": "assistant", "content": content_blocks}],
            "iteration": state["iteration"] + 1,
        }

    def tool_node(state: AgentState) -> dict:
        """Execute all tool calls requested by the LLM."""
        last_msg = state["messages"][-1]
        content = last_msg["content"]
        tool_results = []

        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                fn_name = block["name"]
                fn_args = dict(block["input"])

                # Inject session_id for save_note
                if fn_name == "save_note":
                    fn_args["session_id"] = state.get("session_id", "default")

                fn = TOOL_FUNCTIONS.get(fn_name)
                try:
                    result = fn(**fn_args) if fn else f"Unknown tool: {fn_name}"
                except (TypeError, ValueError) as exc:
                    result = f"Invalid tool arguments: {exc}"

                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block["id"],
                        "content": str(result),
                    }
                )

        return {"messages": [{"role": "user", "content": tool_results}]}

    # ── Routing ───────────────────────────────────────────────────────────────

    def route(state: AgentState) -> str:
        if state["iteration"] >= MAX_ITERATIONS:
            return END
        last = state["messages"][-1]
        content = last.get("content", [])
        if isinstance(content, list):
            has_tools = any(isinstance(b, dict) and b.get("type") == "tool_use" for b in content)
            return "tools" if has_tools else END
        return END

    # ── Graph ─────────────────────────────────────────────────────────────────

    graph = StateGraph(AgentState)
    graph.add_node("llm", llm_node)
    graph.add_node("tools", tool_node)

    graph.add_edge(START, "llm")
    graph.add_conditional_edges("llm", route, {"tools": "tools", END: END})
    graph.add_edge("tools", "llm")
    checkpointer = MemorySaver()
    app = graph.compile(checkpointer=checkpointer)
    return app, checkpointer


def extract_final_answer(messages: list[dict]) -> str:
    """Extract the last text-only assistant message as the final answer."""
    for msg in reversed(messages):
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content", [])
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts = [b["text"] for b in content if isinstance(b, dict) and b.get("type") == "text"]
            if texts:
                return "\n".join(texts)
    return "No final answer produced."


def extract_tool_calls(messages: list[dict]) -> list[dict]:
    """Extract tool call records for display in the UI."""
    calls = []
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        for block in msg.get("content") or []:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                calls.append(
                    {
                        "tool": block["name"],
                        "input": block["input"],
                    }
                )
    return calls
