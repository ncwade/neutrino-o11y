"""Shared JSONL trajectory logger and ATIF-v1.7 export helper."""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class TrajectoryRecord:
    """Shared multi-turn trajectory record across gateway, grading, and training."""

    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    source: str = "gateway_proxy"
    task_category: str = "general"
    tools: list[dict[str, Any]] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)
    passed: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source": self.source,
            "task_category": self.task_category,
            "tools": self.tools,
            "messages": self.messages,
            "passed": self.passed,
            "metadata": self.metadata,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrajectoryRecord":
        return cls(
            id=str(data["id"]),
            source=str(data.get("source", "unknown")),
            task_category=str(data.get("task_category", "general")),
            tools=list(data.get("tools") or []),
            messages=list(data.get("messages") or []),
            passed=data.get("passed"),
            metadata=dict(data.get("metadata") or {}),
        )


class TrajectoryLogger:
    """Thread-safe JSONL trajectory writer."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def append(self, record: TrajectoryRecord | dict[str, Any]) -> None:
        payload = record.to_dict() if isinstance(record, TrajectoryRecord) else record
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with self._lock:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)


def read_trajectories(path: str | Path) -> list[TrajectoryRecord]:
    """Read TrajectoryRecord entries from a JSONL file."""
    p = Path(path)
    if not p.exists():
        return []
    records: list[TrajectoryRecord] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(TrajectoryRecord.from_dict(json.loads(stripped)))
    return records


def to_atif_v1_7(
    record: TrajectoryRecord,
    *,
    agent_name: str = "neutrino-o11y-gateway",
    model_name: str | None = None,
) -> dict[str, Any]:
    """Export a TrajectoryRecord to ATIF-v1.7 (Agent Trajectory Interchange Format)."""
    steps: list[dict[str, Any]] = []
    step_id = 1
    pending_tool_results: dict[str, dict[str, Any]] = {}

    # Pre-index tool responses by tool_call_id for observation pairing.
    for msg in record.messages:
        if msg.get("role") == "tool" and msg.get("tool_call_id"):
            pending_tool_results[str(msg["tool_call_id"])] = msg

    for msg in record.messages:
        role = msg.get("role", "user")
        content = msg.get("content")
        if role == "tool":
            # Attached as observation on the corresponding agent tool_call step when possible.
            continue

        if role in ("system", "developer"):
            source = "system"
        elif role == "assistant":
            source = "agent"
        else:
            source = "user"

        step: dict[str, Any] = {
            "step_id": step_id,
            "source": source,
            "message": "" if content is None else (
                content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
            ),
        }

        if role == "assistant" and msg.get("tool_calls"):
            tool_calls_atif: list[dict[str, Any]] = []
            observations: list[dict[str, Any]] = []
            for tc in msg["tool_calls"]:
                fn = tc.get("function") or {}
                call_id = str(tc.get("id", f"call_{step_id}"))
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except json.JSONDecodeError:
                    parsed_args = {"_raw": raw_args}
                tool_calls_atif.append(
                    {
                        "tool_call_id": call_id,
                        "function_name": str(fn.get("name", "")),
                        "arguments": parsed_args,
                    }
                )
                if call_id in pending_tool_results:
                    tmsg = pending_tool_results[call_id]
                    observations.append(
                        {
                            "source_call_id": call_id,
                            "content": str(tmsg.get("content", "")),
                        }
                    )
            step["tool_calls"] = tool_calls_atif
            if observations:
                step["observation"] = {"results": observations}

        steps.append(step)
        step_id += 1

    resolved_model = model_name or str(record.metadata.get("model", "unknown"))
    final_metrics: dict[str, Any] = {
        "total_steps": len(steps),
    }
    if record.passed is not None:
        final_metrics["passed"] = record.passed
    if "latency_ms" in record.metadata:
        final_metrics["total_latency_ms"] = record.metadata["latency_ms"]
    if "total_tokens" in record.metadata:
        final_metrics["total_tokens"] = record.metadata["total_tokens"]

    return {
        "schema_version": "ATIF-v1.7",
        "session_id": record.id,
        "agent": {
            "name": agent_name,
            "version": "0.1.0",
            "model_name": resolved_model,
        },
        "timestamp": record.metadata.get("timestamp")
        or datetime.now(timezone.utc).isoformat(),
        "steps": steps,
        "final_metrics": final_metrics,
        "extra": {
            "source": record.source,
            "task_category": record.task_category,
            "tools": record.tools,
            "metadata": record.metadata,
        },
    }
