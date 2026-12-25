"""Standalone text-only CLI agent connecting to any Grafana MCP server (stdio or streamable-http)."""

from __future__ import annotations

import argparse
import asyncio
import json
import shlex
import sys
import time
import uuid
from contextlib import AsyncExitStack
from typing import Any, Awaitable, Callable

import httpx

from neutrino_o11y.gateway.normalizer import normalize_chat_completion
from neutrino_o11y.gateway.trajectory import TrajectoryLogger, TrajectoryRecord

DEFAULT_SYSTEM_PROMPT = (
    "You are a concise, grounded observability engineer. "
    "Use the available Grafana/Prometheus/Loki/Tempo MCP tools to discover real datasource UIDs, "
    "metric names, and label names before querying. "
    "Never guess data; base every claim strictly on tool outputs. "
    "If a tool returns an error or empty result, inspect the error, run a discovery tool, and retry."
)


def mcp_tool_to_openai(tool: Any) -> dict[str, Any]:
    """Convert an MCP Tool object (or dict) to OpenAI function-calling tool schema."""
    if isinstance(tool, dict):
        name = tool["name"]
        description = tool.get("description") or ""
        input_schema = tool.get("inputSchema") or tool.get("input_schema") or {"type": "object", "properties": {}}
    else:
        name = tool.name
        description = getattr(tool, "description", "") or ""
        input_schema = getattr(tool, "inputSchema", None) or {"type": "object", "properties": {}}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": input_schema,
        },
    }


def _format_mcp_result(result: Any) -> str:
    """Flatten MCP CallToolResult content blocks into a text string."""
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        return json.dumps(result, ensure_ascii=False)
    content = getattr(result, "content", None)
    if content is None:
        return str(result)
    parts: list[str] = []
    for item in content:
        text = getattr(item, "text", None)
        if text is not None:
            parts.append(str(text))
        elif isinstance(item, dict) and "text" in item:
            parts.append(str(item["text"]))
        else:
            parts.append(str(item))
    joined = "\n".join(parts)
    if getattr(result, "isError", False) and not joined.lower().startswith("error"):
        joined = f"Error: {joined}"
    return joined


async def run_agent_loop(
    *,
    prompt: str,
    tools: list[dict[str, Any]],
    call_tool: Callable[[str, dict[str, Any]], Awaitable[str]],
    base_url: str = "http://127.0.0.1:8080/v1",
    model: str = "neutrino-2",
    api_key: str = "",
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    max_steps: int = 8,
    temperature: float = 0.0,
    timeout: float = 180.0,
    http_client: httpx.AsyncClient | None = None,
    task_category: str = "mcp_cli",
) -> TrajectoryRecord:
    """Run a multi-turn OpenAI tool-calling loop against any async tool dispatcher."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    url = f"{base_url.rstrip('/')}/chat/completions"
    own_client = http_client is None
    client = http_client or httpx.AsyncClient(timeout=httpx.Timeout(timeout))

    t0 = time.perf_counter()
    total_tokens = 0
    steps_taken = 0
    try:
        for step in range(max_steps):
            steps_taken = step + 1
            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
            }
            if tools:
                payload["tools"] = tools

            resp = await client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = normalize_chat_completion(resp.json())

            usage = data.get("usage") or {}
            if isinstance(usage.get("total_tokens"), int):
                total_tokens += usage["total_tokens"]

            choices = data.get("choices") or []
            if not choices:
                break
            msg = choices[0].get("message") or {"role": "assistant", "content": ""}
            messages.append(msg)

            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                break

            for tc in tool_calls:
                fn = tc.get("function") or {}
                tname = str(fn.get("name", ""))
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
                except (ValueError, TypeError):
                    parsed_args = {}
                try:
                    tool_output = await call_tool(tname, parsed_args)
                except Exception as exc:  # noqa: BLE001 - surface tool error back to the model for recovery
                    tool_output = f"Error calling tool '{tname}': {exc}"
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(tc.get("id", f"call_{step}_{tname}")),
                        "name": tname,
                        "content": tool_output,
                    }
                )
    finally:
        if own_client:
            await client.aclose()

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return TrajectoryRecord(
        id=uuid.uuid4().hex,
        source="mcp_client",
        task_category=task_category,
        tools=tools,
        messages=messages,
        passed=None,
        metadata={
            "model": model,
            "base_url": base_url,
            "steps": steps_taken,
            "latency_ms": latency_ms,
            "total_tokens": total_tokens,
        },
    )


async def _run_with_mcp(args: argparse.Namespace) -> TrajectoryRecord:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async with AsyncExitStack() as stack:
        if args.transport == "stdio":
            if not args.stdio_cmd:
                raise ValueError("--stdio-cmd is required when --transport=stdio")
            parts = shlex.split(args.stdio_cmd)
            server_params = StdioServerParameters(command=parts[0], args=parts[1:])
            read_stream, write_stream = await stack.enter_async_context(stdio_client(server_params))
        else:
            from mcp.client.streamable_http import streamablehttp_client

            if not args.mcp_url:
                raise ValueError("--mcp-url is required when --transport=streamable-http")
            read_stream, write_stream, _ = await stack.enter_async_context(streamablehttp_client(args.mcp_url))

        session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
        await session.initialize()

        listed = await session.list_tools()
        openai_tools = [mcp_tool_to_openai(t) for t in listed.tools]

        async def _call_tool(name: str, arguments: dict[str, Any]) -> str:
            res = await session.call_tool(name, arguments)
            return _format_mcp_result(res)

        return await run_agent_loop(
            prompt=args.prompt,
            tools=openai_tools,
            call_tool=_call_tool,
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            max_steps=args.max_steps,
            temperature=args.temperature,
            timeout=args.timeout,
            task_category=args.task_category,
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Text-only Observability MCP Client Agent")
    parser.add_argument("--prompt", required=True, help="User observability task prompt.")
    parser.add_argument("--transport", choices=("stdio", "streamable-http"), default="streamable-http")
    parser.add_argument("--mcp-url", default="http://127.0.0.1:8000/mcp", help="Streamable HTTP MCP server URL.")
    parser.add_argument("--stdio-cmd", default="", help="Command line to launch stdio MCP server (e.g. 'mcp-grafana').")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1", help="OpenAI-compatible proxy or model URL.")
    parser.add_argument("--model", default="neutrino-2")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--task-category", default="mcp_cli")
    parser.add_argument("--save-trajectories", default="", help="Optional JSONL path to append run trajectory.")
    args = parser.parse_args(argv)

    record = asyncio.run(_run_with_mcp(args))
    if args.save_trajectories:
        TrajectoryLogger(args.save_trajectories).append(record)

    final_msg = next((m for m in reversed(record.messages) if m.get("role") == "assistant"), {})
    print(final_msg.get("content") or "", flush=True)
    if args.save_trajectories:
        print(f"[saved trajectory {record.id} -> {args.save_trajectories}]", file=sys.stderr)


if __name__ == "__main__":
    main()
