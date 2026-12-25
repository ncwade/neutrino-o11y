"""Thin OpenAI-compatible HTTP server around mlx-lm for Qwen3.5 benchmarking.

Exposes:
  - GET  /health
  - GET  /v1/models
  - POST /v1/chat/completions

Handles Qwen3 / Qwen3.5 tool-call emission in BOTH formats:
  1. JSON format:
       <tool_call>{"name": "query_prometheus", "arguments": {...}}</tool_call>
  2. XML parameter format (Qwen3.5 / Qwen3-Coder templates):
       <tool_call>
       <function=query_prometheus>
       <parameter=datasourceUid>prom-main</parameter>
       <parameter=expr>up</parameter>
       </function>
       </tool_call>

Also strips leaked `<think>...</think>` blocks from final assistant content while
preserving accurate token usage and latency metadata for the grading harness.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
XML_FUNC_RE = re.compile(r"<function\s*=\s*([^\s>]+)\s*>(.*?)</function>", re.DOTALL | re.IGNORECASE)
XML_PARAM_RE = re.compile(r"<parameter\s*=\s*([^\s>]+)\s*>(.*?)</parameter>", re.DOTALL | re.IGNORECASE)
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)


def _coerce_param_value(raw: str) -> Any:
    """Coerce XML parameter string into JSON value when appropriate."""
    val = raw.strip()
    if not val:
        return ""
    if val in ("true", "false", "null"):
        return json.loads(val)
    if (val.startswith("{") and val.endswith("}")) or (val.startswith("[") and val.endswith("]")):
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return val
    if re.fullmatch(r"-?\d+", val):
        try:
            return int(val)
        except ValueError:
            return val
    if re.fullmatch(r"-?\d+\.\d+", val):
        try:
            return float(val)
        except ValueError:
            return val
    return val


def _make_tool_call(name: str, arguments: dict[str, Any] | str) -> dict[str, Any]:
    if isinstance(arguments, str):
        args_str = arguments
    else:
        args_str = json.dumps(arguments, separators=(",", ":"))
    return {
        "id": f"call_{uuid.uuid4().hex[:12]}",
        "type": "function",
        "function": {
            "name": name.strip(),
            "arguments": args_str,
        },
    }


def _parse_single_tool_block(block: str) -> list[dict[str, Any]]:
    """Parse one `<tool_call>...</tool_call>` payload (JSON or XML)."""
    stripped = block.strip()
    if not stripped:
        return []

    # 1. XML format: <function=name><parameter=k>v</parameter></function>
    xml_matches = XML_FUNC_RE.findall(stripped)
    if xml_matches:
        parsed_calls: list[dict[str, Any]] = []
        for fn_name, body in xml_matches:
            args: dict[str, Any] = {}
            for p_name, p_val in XML_PARAM_RE.findall(body):
                # Strip single leading/trailing newline added by Qwen templates while preserving inner text
                cleaned = p_val
                if cleaned.startswith("\n"):
                    cleaned = cleaned[1:]
                if cleaned.endswith("\n"):
                    cleaned = cleaned[:-1]
                args[p_name.strip()] = _coerce_param_value(cleaned)
            parsed_calls.append(_make_tool_call(fn_name, args))
        return parsed_calls

    # 2. JSON format (optionally wrapped in markdown fences)
    candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError:
        return []

    items = obj if isinstance(obj, list) else [obj]
    calls: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = item.get("name") or (item.get("function") or {}).get("name")
        if not name:
            continue
        raw_args = item.get("arguments")
        if raw_args is None and isinstance(item.get("function"), dict):
            raw_args = item["function"].get("arguments", {})
        if isinstance(raw_args, str):
            try:
                args_obj = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                args_obj = {}
        elif isinstance(raw_args, dict):
            args_obj = raw_args
        else:
            args_obj = {}
        calls.append(_make_tool_call(str(name), args_obj))
    return calls


def parse_model_output(raw_text: str, strip_thinking: bool = True) -> tuple[str, list[dict[str, Any]]]:
    """Split raw Qwen3.5 completion into cleaned assistant text and OpenAI tool_calls."""
    text = raw_text
    if strip_thinking:
        text = THINK_BLOCK_RE.sub("", text)
        # Only strip unclosed <think> if there are no visible answer tags after it
        if "<think>" in text and "<tool_call>" not in text:
            text = UNCLOSED_THINK_RE.sub("", text)

    tool_calls: list[dict[str, Any]] = []
    for block in TOOL_CALL_BLOCK_RE.findall(text):
        tool_calls.extend(_parse_single_tool_block(block))

    cleaned = TOOL_CALL_BLOCK_RE.sub("", text).strip()
    # Strip trailing special tokens if tokenizer left them behind
    for tok in ("<|im_end|>", "<|endoftext|>"):
        if cleaned.endswith(tok):
            cleaned = cleaned[: -len(tok)].rstrip()
    return cleaned, tool_calls


def normalize_messages_for_template(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI tool_call arguments JSON strings into dicts for HF Jinja chat templates."""
    out: list[dict[str, Any]] = []
    for m in messages:
        msg = dict(m)
        if msg.get("tool_calls"):
            new_tcs = []
            for tc in msg["tool_calls"]:
                tc_copy = dict(tc)
                fn = dict(tc_copy.get("function", {}))
                raw_args = fn.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        parsed = json.loads(raw_args) if raw_args.strip() else {}
                        fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                    except json.JSONDecodeError:
                        fn["arguments"] = {}
                elif raw_args is None:
                    fn["arguments"] = {}
                tc_copy["function"] = fn
                new_tcs.append(tc_copy)
            msg["tool_calls"] = new_tcs
        # Ensure content is string (not None) for templates that iterate/concatenate content
        if msg.get("content") is None:
            msg["content"] = ""
        out.append(msg)
    return out


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str | None = None
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    max_tokens: int = Field(default=1024, ge=1, le=8192)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    stream: bool = False


class MLXBackend:
    """Lazy-loading wrapper around mlx_lm.load + mlx_lm.generate."""

    def __init__(
        self,
        model_path: str,
        adapter_path: str | None = None,
        model_id: str | None = None,
        enable_thinking: bool = False,
    ) -> None:
        self.model_path = model_path
        self.adapter_path = adapter_path
        self.model_id = model_id or model_path
        self.enable_thinking = enable_thinking
        self._model: Any = None
        self._tokenizer: Any = None
        self._lock = asyncio.Lock()

    def load(self) -> None:
        if self._model is not None:
            return
        from mlx_lm import load as mlx_load

        if self.adapter_path:
            self._model, self._tokenizer = mlx_load(self.model_path, adapter_path=self.adapter_path)
        else:
            self._model, self._tokenizer = mlx_load(self.model_path)

    def render_prompt(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> str:
        norm_msgs = normalize_messages_for_template(messages)
        kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if tools:
            kwargs["tools"] = tools
        try:
            return self._tokenizer.apply_chat_template(
                norm_msgs,
                enable_thinking=self.enable_thinking,
                **kwargs,
            )
        except TypeError:
            return self._tokenizer.apply_chat_template(norm_msgs, **kwargs)

    def generate_sync(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> dict[str, Any]:
        self.load()
        from mlx_lm import generate as mlx_generate
        from mlx_lm.sample_utils import make_sampler

        prompt = self.render_prompt(messages, tools)
        prompt_tokens = len(self._tokenizer.encode(prompt))
        sampler = make_sampler(temp=temperature, top_p=top_p)

        t0 = time.monotonic()
        raw_output = mlx_generate(
            self._model,
            self._tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=sampler,
            verbose=False,
        )
        elapsed = time.monotonic() - t0
        completion_tokens = len(self._tokenizer.encode(raw_output))
        return {
            "raw_output": raw_output,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "elapsed_seconds": elapsed,
        }


def create_app(backend: MLXBackend | Any) -> FastAPI:
    app = FastAPI(title="neutrino-o11y MLX OpenAI Server", version="0.1.0")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": backend.model_id,
            "model_path": getattr(backend, "model_path", backend.model_id),
            "loaded": getattr(backend, "_model", None) is not None,
        }

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": backend.model_id,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "neutrino-o11y-mlx",
                }
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest) -> JSONResponse:
        if req.stream:
            raise HTTPException(status_code=400, detail="Streaming is not supported by this benchmark server.")
        lock = getattr(backend, "_lock", None)
        if lock is not None:
            async with lock:
                gen = await asyncio.to_thread(
                    backend.generate_sync,
                    req.messages,
                    req.tools,
                    req.max_tokens,
                    req.temperature,
                    req.top_p,
                )
        else:
            gen = backend.generate_sync(
                req.messages,
                req.tools,
                req.max_tokens,
                req.temperature,
                req.top_p,
            )

        content, tool_calls = parse_model_output(gen["raw_output"])
        message: dict[str, Any] = {"role": "assistant", "content": content or ("" if not tool_calls else None)}
        finish_reason = "stop"
        if tool_calls:
            message["tool_calls"] = tool_calls
            finish_reason = "tool_calls"

        prompt_toks = int(gen["prompt_tokens"])
        comp_toks = int(gen["completion_tokens"])
        elapsed = float(gen.get("elapsed_seconds", 0.0))

        payload = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.model or backend.model_id,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_toks,
                "completion_tokens": comp_toks,
                "total_tokens": prompt_toks + comp_toks,
            },
            "timings": {
                "elapsed_seconds": round(elapsed, 4),
                "tokens_per_second": round(comp_toks / max(elapsed, 1e-6), 2),
            },
        }
        return JSONResponse(payload)

    return app


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    parser = argparse.ArgumentParser(description="Serve an MLX model with OpenAI-compatible tool calling.")
    parser.add_argument("--model", required=True, help="HF repo ID or local path to fused MLX checkpoint.")
    parser.add_argument("--adapter-path", default=None, help="Optional LoRA adapter directory.")
    parser.add_argument("--model-id", default=None, help="Model ID reported on /v1/models.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--preload", action="store_true", help="Load model weights before serving.")
    args = parser.parse_args(argv)

    backend = MLXBackend(
        model_path=args.model,
        adapter_path=args.adapter_path,
        model_id=args.model_id or args.model,
        enable_thinking=args.enable_thinking,
    )
    if args.preload:
        backend.load()
    app = create_app(backend)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
