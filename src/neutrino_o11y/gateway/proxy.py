"""FastAPI OpenAI-compatible Observability RAG & Normalization Proxy."""

from __future__ import annotations

import argparse
import os
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from neutrino_o11y.gateway.normalizer import normalize_chat_completion
from neutrino_o11y.gateway.rag import HybridRAGRetriever, inject_rag_context
from neutrino_o11y.gateway.trajectory import TrajectoryLogger, TrajectoryRecord


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class ProxyConfig:
    """Configuration for the Neutrino-2 Observability Gateway proxy."""

    upstream_base_url: str = "http://127.0.0.1:8000/v1"
    upstream_api_key: str = ""
    rag_enabled: bool = True
    rag_max_chars: int = 2400
    rag_top_k: int = 4
    rag_recovery_max_chars: int = 700
    rag_recovery_top_k: int = 2
    strip_think: bool = True
    extract_inline_tool_calls: bool = True
    trajectory_log_path: str | None = None
    model_override: str | None = None
    timeout_seconds: float = 180.0
    host: str = "0.0.0.0"
    port: int = 8080

    @classmethod
    def from_env(cls) -> "ProxyConfig":
        return cls(
            upstream_base_url=os.getenv("NEUTRINO_UPSTREAM_URL", "http://127.0.0.1:8000/v1"),
            upstream_api_key=os.getenv("NEUTRINO_UPSTREAM_API_KEY", ""),
            rag_enabled=_env_bool("NEUTRINO_RAG_ENABLED", True),
            rag_max_chars=int(os.getenv("NEUTRINO_RAG_MAX_CHARS", "2400")),
            rag_top_k=int(os.getenv("NEUTRINO_RAG_TOP_K", "4")),
            rag_recovery_max_chars=int(os.getenv("NEUTRINO_RAG_RECOVERY_MAX_CHARS", "700")),
            rag_recovery_top_k=int(os.getenv("NEUTRINO_RAG_RECOVERY_TOP_K", "2")),
            strip_think=_env_bool("NEUTRINO_STRIP_THINK", True),
            extract_inline_tool_calls=_env_bool("NEUTRINO_EXTRACT_TOOL_CALLS", True),
            trajectory_log_path=os.getenv("NEUTRINO_TRAJECTORY_LOG") or None,
            model_override=os.getenv("NEUTRINO_MODEL_OVERRIDE") or None,
            timeout_seconds=float(os.getenv("NEUTRINO_TIMEOUT", "180.0")),
            host=os.getenv("NEUTRINO_PROXY_HOST", "0.0.0.0"),
            port=int(os.getenv("NEUTRINO_PROXY_PORT", "8080")),
        )

    @property
    def normalized_upstream(self) -> str:
        return self.upstream_base_url.rstrip("/")


def _build_upstream_headers(request: Request, config: ProxyConfig) -> dict[str, str]:
    headers: dict[str, str] = {"Content-Type": "application/json"}
    incoming_auth = request.headers.get("authorization")
    if incoming_auth:
        headers["Authorization"] = incoming_auth
    elif config.upstream_api_key:
        headers["Authorization"] = f"Bearer {config.upstream_api_key}"
    return headers


def create_app(
    config: ProxyConfig | None = None,
    *,
    retriever: HybridRAGRetriever | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Create the FastAPI OpenAI-compatible gateway application."""
    cfg = config or ProxyConfig.from_env()
    rag = retriever or HybridRAGRetriever()
    logger = TrajectoryLogger(cfg.trajectory_log_path) if cfg.trajectory_log_path else None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        client_kwargs: dict[str, Any] = {
            "timeout": httpx.Timeout(cfg.timeout_seconds),
        }
        if transport is not None:
            client_kwargs["transport"] = transport
        async with httpx.AsyncClient(**client_kwargs) as client:
            app.state.http_client = client
            yield

    app = FastAPI(
        title="Neutrino-2 Observability Gateway",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.config = cfg
    app.state.retriever = rag
    app.state.trajectory_logger = logger

    def _client() -> httpx.AsyncClient:
        client = getattr(app.state, "http_client", None)
        if client is None:
            client = httpx.AsyncClient(timeout=httpx.Timeout(cfg.timeout_seconds), transport=transport)
            app.state.http_client = client
        return client

    @app.get("/health")
    async def health(deep: bool = False) -> dict[str, Any]:
        info: dict[str, Any] = {
            "status": "ok",
            "upstream": cfg.normalized_upstream,
            "rag_enabled": cfg.rag_enabled,
            "kb_chunks": len(rag.chunks),
            "strip_think": cfg.strip_think,
            "trajectory_logging": logger is not None,
        }
        if deep:
            try:
                resp = await _client().get(f"{cfg.normalized_upstream}/models")
                info["upstream_status"] = resp.status_code
                info["upstream_reachable"] = resp.status_code < 500
            except httpx.HTTPError as exc:
                info["upstream_reachable"] = False
                info["upstream_error"] = str(exc)
        return info

    @app.get("/v1/models")
    async def list_models(request: Request) -> JSONResponse:
        headers = _build_upstream_headers(request, cfg)
        try:
            resp = await _client().get(f"{cfg.normalized_upstream}/models", headers=headers)
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Upstream unreachable: {exc}") from exc

        try:
            payload = resp.json()
        except ValueError:
            return JSONResponse(status_code=resp.status_code, content={"raw": resp.text})
        return JSONResponse(status_code=resp.status_code, content=payload)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Any:
        try:
            body: dict[str, Any] = await request.json()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc

        messages = body.get("messages")
        if not isinstance(messages, list):
            raise HTTPException(status_code=400, detail="Request body must include a 'messages' list.")

        orig_messages = messages
        rag_chunk_ids: list[str] = []
        error_recovery_triggered = False

        if cfg.rag_enabled:
            injected, results, err_ctx = inject_rag_context(
                messages,
                rag,
                top_k=cfg.rag_top_k,
                max_chars=cfg.rag_max_chars,
                recovery_top_k=cfg.rag_recovery_top_k,
                recovery_max_chars=cfg.rag_recovery_max_chars,
            )
            body["messages"] = injected
            rag_chunk_ids = [r.chunk.id for r in results]
            error_recovery_triggered = err_ctx.is_error

        if cfg.model_override:
            body["model"] = cfg.model_override

        headers = _build_upstream_headers(request, cfg)
        upstream_url = f"{cfg.normalized_upstream}/chat/completions"
        resp_headers = {
            "X-Neutrino-RAG-Chunks": ",".join(rag_chunk_ids),
            "X-Neutrino-Error-Recovery": "true" if error_recovery_triggered else "false",
        }

        if body.get("stream"):
            async def _stream() -> AsyncIterator[bytes]:
                async with _client().stream("POST", upstream_url, json=body, headers=headers) as upstream_resp:
                    async for chunk in upstream_resp.aiter_bytes():
                        yield chunk

            return StreamingResponse(
                _stream(),
                media_type="text/event-stream",
                headers=resp_headers,
            )

        t0 = time.perf_counter()
        try:
            upstream_resp = await _client().post(upstream_url, json=body, headers=headers)
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Upstream unreachable: {exc}") from exc
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if upstream_resp.status_code >= 400:
            try:
                err_payload = upstream_resp.json()
            except ValueError:
                err_payload = {"error": {"message": upstream_resp.text, "type": "upstream_error"}}
            return JSONResponse(status_code=upstream_resp.status_code, content=err_payload, headers=resp_headers)

        try:
            raw_payload = upstream_resp.json()
        except ValueError as exc:
            raise HTTPException(status_code=502, detail=f"Upstream returned invalid JSON: {exc}") from exc

        normalized = normalize_chat_completion(
            raw_payload,
            strip_think=cfg.strip_think,
            extract_inline_tool_calls=cfg.extract_inline_tool_calls,
        )

        if logger is not None:
            assistant_msg: dict[str, Any] = {}
            choices = normalized.get("choices") or []
            if choices and isinstance(choices[0], dict):
                assistant_msg = choices[0].get("message") or {}
            logged_messages = list(orig_messages) + ([assistant_msg] if assistant_msg else [])
            usage = normalized.get("usage") or {}
            logger.append(
                TrajectoryRecord(
                    id=str(normalized.get("id") or uuid.uuid4().hex),
                    source="gateway_proxy",
                    task_category=request.headers.get("x-neutrino-task-category", "proxy"),
                    tools=list(body.get("tools") or []),
                    messages=logged_messages,
                    passed=None,
                    metadata={
                        "model": normalized.get("model") or body.get("model"),
                        "latency_ms": latency_ms,
                        "rag_chunks": rag_chunk_ids,
                        "error_recovery_triggered": error_recovery_triggered,
                        "total_tokens": usage.get("total_tokens"),
                    },
                )
            )

        return JSONResponse(status_code=200, content=normalized, headers=resp_headers)

    return app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Neutrino-2 Observability RAG Gateway Proxy")
    parser.add_argument("--host", default=os.getenv("NEUTRINO_PROXY_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.getenv("NEUTRINO_PROXY_PORT", "8080")))
    parser.add_argument("--upstream", default=os.getenv("NEUTRINO_UPSTREAM_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--upstream-api-key", default=os.getenv("NEUTRINO_UPSTREAM_API_KEY", ""))
    parser.add_argument("--rag", action=argparse.BooleanOptionalAction, default=_env_bool("NEUTRINO_RAG_ENABLED", True))
    parser.add_argument("--rag-max-chars", type=int, default=int(os.getenv("NEUTRINO_RAG_MAX_CHARS", "2400")))
    parser.add_argument("--rag-top-k", type=int, default=int(os.getenv("NEUTRINO_RAG_TOP_K", "4")))
    parser.add_argument("--strip-think", action=argparse.BooleanOptionalAction, default=_env_bool("NEUTRINO_STRIP_THINK", True))
    parser.add_argument("--log-trajectories", default=os.getenv("NEUTRINO_TRAJECTORY_LOG") or None)
    parser.add_argument("--model-override", default=os.getenv("NEUTRINO_MODEL_OVERRIDE") or None)
    parser.add_argument("--timeout", type=float, default=float(os.getenv("NEUTRINO_TIMEOUT", "180.0")))
    args = parser.parse_args(argv)

    cfg = ProxyConfig(
        upstream_base_url=args.upstream,
        upstream_api_key=args.upstream_api_key,
        rag_enabled=args.rag,
        rag_max_chars=args.rag_max_chars,
        rag_top_k=args.rag_top_k,
        strip_think=args.strip_think,
        trajectory_log_path=args.log_trajectories,
        model_override=args.model_override,
        timeout_seconds=args.timeout,
        host=args.host,
        port=args.port,
    )
    app = create_app(cfg)
    uvicorn.run(app, host=cfg.host, port=cfg.port)


if __name__ == "__main__":
    main()
