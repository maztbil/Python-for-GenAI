# backend/tools.py
import json
import re
from datetime import datetime

from backend.arithmetic import evaluate_arithmetic

# ── Tool registry ─────────────────────────────────────────────────────────────
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate mathematical expressions. Supports Python math syntax including math.sqrt(), math.pi, etc.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Python math expression to evaluate",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "python_repl",
            "description": "Evaluate a numeric Python expression or print(expression).",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Numeric Python expression, optionally wrapped in print()",
                    }
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Look up matching entries in a small sample catalog of public documentation.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Search query"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_datetime",
            "description": "Get the current date and time.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_note",
            "description": "Save a note or result to the session memory for later reference.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Short title for the note"},
                    "content": {"type": "string", "description": "Note content"},
                },
                "required": ["title", "content"],
            },
        },
    },
]

# ── Tool implementations ──────────────────────────────────────────────────────


def calculator(expression: str) -> str:
    return evaluate_arithmetic(expression)


def python_repl(code: str) -> str:
    """Evaluate a single numeric Python expression, optionally wrapped in print()."""
    expression = code.strip()
    if expression.startswith("print(") and expression.endswith(")"):
        expression = expression[6:-1]
    return evaluate_arithmetic(expression)


DOCUMENTATION = [
    {
        "title": "LangGraph",
        "url": "https://docs.langchain.com/oss/python/langgraph/overview",
        "snippet": "Build stateful workflows with nodes, routing, and checkpoints.",
    },
    {
        "title": "FastAPI",
        "url": "https://fastapi.tiangolo.com/",
        "snippet": "Build Python APIs with runtime validation and OpenAPI documentation.",
    },
    {
        "title": "Streamlit",
        "url": "https://docs.streamlit.io/",
        "snippet": "Build interactive Python data apps with widgets and session state.",
    },
]


def web_search(query: str) -> str:
    """Search the local sample documentation catalog."""
    words = set(re.findall(r"[a-z0-9]+", query.lower()))
    results = [
        doc
        for doc in DOCUMENTATION
        if words.intersection(re.findall(r"[a-z0-9]+", doc["title"].lower()))
    ]
    return json.dumps({"catalog": "sample documentation", "results": results})


def get_datetime() -> str:
    return datetime.now().strftime("%A, %B %d %Y at %H:%M:%S")


# Notes store (in-memory per session - persisted to SQLite by memory.py)
_session_notes: dict[str, list[dict]] = {}


def save_note(title: str, content: str, session_id: str = "default") -> str:
    if session_id not in _session_notes:
        _session_notes[session_id] = []
    _session_notes[session_id].append({"title": title, "content": content})
    return f"Note '{title}' saved successfully."


def get_notes(session_id: str = "default") -> list[dict]:
    return _session_notes.get(session_id, [])


TOOL_FUNCTIONS = {
    "calculator": calculator,
    "python_repl": python_repl,
    "web_search": web_search,
    "get_datetime": get_datetime,
    "save_note": save_note,
}
