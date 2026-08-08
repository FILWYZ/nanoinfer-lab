"""OpenAI-compatible FastAPI surface for NanoInfer serving."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Literal, Protocol

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from .serving import AsyncRequestManager, CompletionResult, ServingRequestError


class ServingTokenizer(Protocol):
    eos_token_id: int | None

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]: ...

    def decode(
        self,
        token_ids: Sequence[int],
        *,
        skip_special_tokens: bool = False,
    ) -> str: ...

    def apply_chat_template(
        self,
        messages: Sequence[dict[str, str]],
        *,
        add_generation_prompt: bool = True,
    ) -> list[int]: ...


class CompletionPayload(BaseModel):
    model: str
    prompt: str
    max_tokens: int = Field(default=16, ge=0)
    stream: bool = False
    temperature: float = 0.0
    top_p: float = 1.0
    n: int = 1
    stop: str | list[str] | None = None


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str


class ChatCompletionPayload(BaseModel):
    model: str
    messages: list[ChatMessage]
    max_tokens: int = Field(default=16, ge=0)
    stream: bool = False
    temperature: float = 0.0
    top_p: float = 1.0
    n: int = 1
    stop: str | list[str] | None = None


def create_app(
    manager: AsyncRequestManager,
    tokenizer: ServingTokenizer,
    *,
    model_id: str,
) -> FastAPI:
    if not isinstance(manager, AsyncRequestManager):
        raise TypeError("manager must be an AsyncRequestManager")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty string")

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await manager.start()
        try:
            yield
        finally:
            await manager.shutdown()

    app = FastAPI(title="NanoInfer", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, object]:
        return {"status": "ok" if manager.running else "starting"}

    @app.get("/v1/models")
    async def models() -> dict[str, object]:
        return {
            "object": "list",
            "data": [
                {
                    "id": model_id,
                    "object": "model",
                    "created": 0,
                    "owned_by": "nanoinfer",
                }
            ],
        }

    @app.get("/metrics")
    async def metrics() -> Response:
        snapshot = manager.snapshot()
        lines = [
            "# TYPE nanoinfer_requests_submitted_total counter",
            f"nanoinfer_requests_submitted_total {snapshot.submitted_requests}",
            "# TYPE nanoinfer_requests_completed_total counter",
            f"nanoinfer_requests_completed_total {snapshot.completed_requests}",
            "# TYPE nanoinfer_requests_failed_total counter",
            f"nanoinfer_requests_failed_total {snapshot.failed_requests}",
            "# TYPE nanoinfer_requests_active gauge",
            f"nanoinfer_requests_active {snapshot.active_requests}",
            "# TYPE nanoinfer_tokens_emitted_total counter",
            f"nanoinfer_tokens_emitted_total {snapshot.emitted_tokens}",
            "# TYPE nanoinfer_worker_iterations_total counter",
            f"nanoinfer_worker_iterations_total {snapshot.worker_iterations}",
            "# TYPE nanoinfer_waiting_requests gauge",
            f"nanoinfer_waiting_requests {snapshot.waiting_requests}",
            "# TYPE nanoinfer_running_requests gauge",
            f"nanoinfer_running_requests {snapshot.running_requests}",
            "# TYPE nanoinfer_kv_used_tokens gauge",
            f"nanoinfer_kv_used_tokens {snapshot.kv_used_tokens}",
            "# TYPE nanoinfer_kv_capacity_tokens gauge",
            f"nanoinfer_kv_capacity_tokens {snapshot.kv_capacity_tokens}",
            "# TYPE nanoinfer_kv_utilization gauge",
            f"nanoinfer_kv_utilization {snapshot.kv_utilization}",
            "# TYPE nanoinfer_cuda_graph_captures_total counter",
            f"nanoinfer_cuda_graph_captures_total {snapshot.graph_captures}",
            "# TYPE nanoinfer_cuda_graph_replays_total counter",
            f"nanoinfer_cuda_graph_replays_total {snapshot.graph_replays}",
            "# TYPE nanoinfer_cuda_graph_fallbacks_total counter",
            f"nanoinfer_cuda_graph_fallbacks_total {snapshot.graph_fallback_calls}",
        ]
        return Response("\n".join(lines) + "\n", media_type="text/plain")

    @app.post("/v1/completions")
    async def completions(payload: CompletionPayload) -> Response:
        _validate_generation_fields(payload, model_id)
        prompt_tokens = tuple(tokenizer.encode(payload.prompt))
        handle = await _submit(manager, prompt_tokens, payload.max_tokens, tokenizer)
        if payload.stream:
            return StreamingResponse(
                _completion_stream(handle, tokenizer, model_id),
                media_type="text/event-stream",
            )
        result = await _await_result(handle)
        return JSONResponse(_completion_response(result, tokenizer, model_id))

    @app.post("/v1/chat/completions")
    async def chat_completions(payload: ChatCompletionPayload) -> Response:
        _validate_generation_fields(payload, model_id)
        if not payload.messages:
            raise HTTPException(status_code=400, detail="messages must not be empty")
        messages = [
            {"role": message.role, "content": message.content}
            for message in payload.messages
        ]
        prompt_tokens = tuple(tokenizer.apply_chat_template(messages))
        handle = await _submit(manager, prompt_tokens, payload.max_tokens, tokenizer)
        if payload.stream:
            return StreamingResponse(
                _chat_stream(handle, tokenizer, model_id),
                media_type="text/event-stream",
            )
        result = await _await_result(handle)
        response = _completion_response(result, tokenizer, model_id)
        response["object"] = "chat.completion"
        choice = response["choices"][0]
        choice["message"] = {
            "role": "assistant",
            "content": choice.pop("text"),
        }
        return JSONResponse(response)

    return app


def _validate_generation_fields(
    payload: CompletionPayload | ChatCompletionPayload,
    model_id: str,
) -> None:
    if payload.model != model_id:
        raise HTTPException(status_code=404, detail=f"unknown model: {payload.model}")
    if payload.n != 1:
        raise HTTPException(status_code=400, detail="NanoInfer currently supports n=1")
    if payload.temperature != 0.0 or payload.top_p != 1.0:
        raise HTTPException(
            status_code=400,
            detail="Continuous serving currently supports greedy decoding only",
        )
    if payload.stop is not None:
        raise HTTPException(
            status_code=400,
            detail="text stop sequences are not yet supported by continuous serving",
        )


async def _submit(
    manager: AsyncRequestManager,
    prompt_tokens: tuple[int, ...],
    max_tokens: int,
    tokenizer: ServingTokenizer,
):
    eos = () if tokenizer.eos_token_id is None else (tokenizer.eos_token_id,)
    try:
        return await manager.submit(
            prompt_tokens,
            max_new_tokens=max_tokens,
            eos_token_ids=eos,
        )
    except (TypeError, ValueError, RuntimeError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


async def _await_result(handle) -> CompletionResult:
    try:
        return await handle.result()
    except ServingRequestError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


def _completion_response(
    result: CompletionResult,
    tokenizer: ServingTokenizer,
    model_id: str,
) -> dict[str, object]:
    return {
        "id": result.request_id,
        "object": "text_completion",
        "created": int(result.created_at_s),
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "text": tokenizer.decode(result.generated_token_ids),
                "finish_reason": result.finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": len(result.prompt_token_ids),
            "completion_tokens": len(result.generated_token_ids),
            "total_tokens": len(result.prompt_token_ids)
            + len(result.generated_token_ids),
        },
    }


async def _completion_stream(handle, tokenizer, model_id: str):
    token_ids: list[int] = []
    rendered = ""
    async for event in handle.events():
        if event.error_detail is not None:
            yield _sse({"error": {"message": event.error_detail}})
            yield "data: [DONE]\n\n"
            return
        text = ""
        if event.token_id is not None:
            token_ids.append(event.token_id)
            current = tokenizer.decode(token_ids)
            text = current.removeprefix(rendered)
            rendered = current
        yield _sse(
            {
                "id": event.request_id,
                "object": "text_completion",
                "created": int(time.time()),
                "model": model_id,
                "choices": [
                    {
                        "index": 0,
                        "text": text,
                        "finish_reason": event.finish_reason,
                    }
                ],
            }
        )
        if event.terminal:
            yield "data: [DONE]\n\n"


async def _chat_stream(handle, tokenizer, model_id: str):
    yield _sse(
        {
            "id": handle.request_id,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": model_id,
            "choices": [
                {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
            ],
        }
    )
    token_ids: list[int] = []
    rendered = ""
    async for event in handle.events():
        if event.error_detail is not None:
            yield _sse({"error": {"message": event.error_detail}})
            yield "data: [DONE]\n\n"
            return
        text = ""
        if event.token_id is not None:
            token_ids.append(event.token_id)
            current = tokenizer.decode(token_ids)
            text = current.removeprefix(rendered)
            rendered = current
        yield _sse(
            {
                "id": event.request_id,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model_id,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": text} if text else {},
                        "finish_reason": event.finish_reason,
                    }
                ],
            }
        )
        if event.terminal:
            yield "data: [DONE]\n\n"


def _sse(payload: dict[str, object]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
