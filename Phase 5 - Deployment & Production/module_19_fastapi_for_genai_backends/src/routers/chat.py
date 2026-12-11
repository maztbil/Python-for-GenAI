# src/routers/chat.py
import json
import time
from typing import AsyncGenerator, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from src.middleware.rate_limit import log_to_db, rate_limit_dep
from src.models.requests import ChatRequest
from src.models.responses import ChatResponse

router = APIRouter(dependencies=[Depends(rate_limit_dep)])


# ── Non-streaming endpoint ────────────────────────────────────────────────────
@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    req: Request,
    background_tasks: BackgroundTasks,
) -> ChatResponse:
    start = time.perf_counter()
    api_messages = [{"role": m.role, "content": m.content} for m in request.messages]
    if request.model.startswith("claude"):
        client = req.app.state.anthropic
        if client is None:
            raise HTTPException(status_code=503, detail="Configure ANTHROPIC_API_KEY.")
        response = await client.messages.create(
            model=request.model,
            max_tokens=request.max_tokens,
            messages=api_messages,
            **({"system": request.system_prompt} if request.system_prompt else {}),
        )
        answer = "".join(block.text for block in response.content if block.type == "text")
        input_tokens, output_tokens = response.usage.input_tokens, response.usage.output_tokens
    else:
        client = req.app.state.openai
        if client is None:
            raise HTTPException(status_code=503, detail="Configure OPENAI_API_KEY.")
        if request.system_prompt:
            api_messages.insert(0, {"role": "system", "content": request.system_prompt})
        response = await client.chat.completions.create(
            model=request.model,
            max_tokens=request.max_tokens,
            messages=api_messages,
            temperature=request.temperature,
        )
        answer = response.choices[0].message.content or ""
        input_tokens, output_tokens = response.usage.prompt_tokens, response.usage.completion_tokens
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    req.app.state.tokens_total += input_tokens + output_tokens
    background_tasks.add_task(
        log_to_db,
        request.session_id or "default",
        request.messages[-1].content,
        answer,
        input_tokens + output_tokens,
        latency_ms,
    )
    return ChatResponse(
        response=answer,
        session_id=request.session_id,
        model=request.model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
    )


# ── Streaming endpoint (Server-Sent Events) ───────────────────────────────────
async def stream_chat_response(
    client,
    messages: list[dict],
    model: str,
    max_tokens: int,
    system_prompt: Optional[str],
) -> AsyncGenerator[str, None]:
    """
    Yield SSE-formatted events.
    Format: "data: {json}\n\n"
    Client reads: EventSource or fetch with ReadableStream
    """
    try:
        async with client.messages.stream(
            model=model,
            max_tokens=max_tokens,
            messages=messages,
            **({"system": system_prompt} if system_prompt else {}),
        ) as stream:
            async for text in stream.text_stream:
                event = json.dumps({"type": "token", "content": text})
                yield f"data: {event}\n\n"

        # Send final usage stats
        final = await stream.get_final_message()
        done_event = json.dumps(
            {
                "type": "done",
                "input_tokens": final.usage.input_tokens,
                "output_tokens": final.usage.output_tokens,
            }
        )
        yield f"data: {done_event}\n\n"

    except Exception as e:
        error_event = json.dumps({"type": "error", "detail": str(e)})
        yield f"data: {error_event}\n\n"


@router.post("/chat/stream")
async def chat_stream(
    request: ChatRequest,
    req: Request,
) -> StreamingResponse:
    if not request.model.startswith("claude"):
        raise HTTPException(status_code=422, detail="This streaming example uses a Claude model.")
    client = req.app.state.anthropic
    if client is None:
        raise HTTPException(status_code=503, detail="Configure ANTHROPIC_API_KEY.")
    api_messages = [{"role": m.role, "content": m.content} for m in request.messages]

    return StreamingResponse(
        stream_chat_response(
            client=client,
            messages=api_messages,
            model=request.model,
            max_tokens=request.max_tokens,
            system_prompt=request.system_prompt,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # disable nginx buffering
            "Transfer-Encoding": "chunked",
        },
    )
