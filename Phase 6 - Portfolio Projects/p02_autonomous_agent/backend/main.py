# backend/main.py
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from anthropic import APIConnectionError, APIStatusError, APITimeoutError
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.sse import EventSourceResponse
from pydantic import BaseModel, Field

load_dotenv()

from backend.agent import (
    MAX_ITERATIONS,
    extract_final_answer,
    extract_tool_calls,
    make_agent,
)

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.agent, app.state.checkpointer = make_agent()
    app.state.start_time = time.time()
    yield


app = FastAPI(title="Autonomous Agent API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=10_000)
    session_id: str = Field(default="default", max_length=128)
    model: str = Field(default="claude-opus-5")


class QueryResponse(BaseModel):
    answer: str
    tool_calls: list[dict]
    iterations: int
    session_id: str
    latency_ms: float


@app.post("/agent/query", response_model=QueryResponse)
async def agent_query(req: QueryRequest):
    """Run the agent and return the complete response."""
    start = time.perf_counter()
    agent = app.state.agent
    config = {
        "configurable": {"thread_id": req.session_id},
        "recursion_limit": 2 * MAX_ITERATIONS + 2,
    }

    initial_state = {
        "messages": [{"role": "user", "content": req.query}],
        "iteration": 0,
        "session_id": req.session_id,
        "model": req.model,
    }

    result = await agent.ainvoke(initial_state, config=config)

    return QueryResponse(
        answer=extract_final_answer(result["messages"]),
        tool_calls=extract_tool_calls(result["messages"]),
        iterations=result["iteration"],
        session_id=req.session_id,
        latency_ms=round((time.perf_counter() - start) * 1000, 2),
    )


async def run_agent_stream(query: str, session_id: str, model: str) -> AsyncIterator[dict]:
    """Run the agent and stream progress events as SSE."""
    agent = app.state.agent
    config = {"configurable": {"thread_id": session_id}, "recursion_limit": 2 * MAX_ITERATIONS + 2}

    # Stream each step event
    initial_state = {
        "messages": [{"role": "user", "content": query}],
        "iteration": 0,
        "session_id": session_id,
        "model": model,
    }

    # Use astream for async streaming of graph events
    async for event in agent.astream(initial_state, config=config, stream_mode="updates"):
        for node_name, node_output in event.items():
            if node_name == "llm":
                # Check for tool calls in progress
                messages = node_output.get("messages", [])
                for msg in messages:
                    content = msg.get("content", [])
                    if isinstance(content, list):
                        for block in content:
                            if isinstance(block, dict) and block.get("type") == "tool_use":
                                yield {
                                    "type": "tool_call",
                                    "tool": block["name"],
                                    "input": block["input"],
                                }
                            elif (
                                isinstance(block, dict)
                                and block.get("type") == "text"
                                and block.get("text")
                            ):
                                yield {"type": "assistant_text", "text": block["text"][:200]}

            elif node_name == "tools":
                messages = node_output.get("messages", [])
                for msg in messages:
                    for result_block in msg.get("content") or []:
                        if (
                            isinstance(result_block, dict)
                            and result_block.get("type") == "tool_result"
                        ):
                            yield {
                                "type": "tool_result",
                                "content": str(result_block.get("content", ""))[:300],
                            }

    # Final answer
    final_state = await agent.aget_state(config)
    answer = extract_final_answer(final_state.values.get("messages", []))
    yield {"type": "done", "answer": answer}


@app.post("/agent/query/stream", response_class=EventSourceResponse)
async def agent_stream(req: QueryRequest) -> AsyncIterator[dict]:
    """Stream agent progress events as Server-Sent Events."""
    try:
        async for event in run_agent_stream(req.query, req.session_id, req.model):
            yield event
    except APITimeoutError:
        log.warning("LLMSRelay request timed out")
        yield {"type": "error", "message": "LLMSRelay took too long to respond. Try again."}
    except APIConnectionError:
        log.warning("Connection to LLMSRelay failed")
        yield {
            "type": "error",
            "message": "The backend could not reach LLMSRelay. Check its network or proxy settings.",
        }
    except APIStatusError as exc:
        log.warning("LLMSRelay returned HTTP %s", exc.status_code)
        message = f"LLMSRelay returned HTTP {exc.status_code}. Check the provider and model settings."
        if exc.status_code in (401, 403):
            message = "LLMSRelay refused access. Check ANTHROPIC_API_KEY and model access."
        yield {"type": "error", "message": message}


@app.get("/agent/sessions/{session_id}/notes")
async def get_session_notes(session_id: str) -> dict:
    """Return notes saved by the agent in this session."""
    from backend.tools import get_notes

    return {"session_id": session_id, "notes": get_notes(session_id)}


@app.get("/health")
async def health():
    return {"status": "ok", "uptime_s": round(time.time() - app.state.start_time, 1)}
