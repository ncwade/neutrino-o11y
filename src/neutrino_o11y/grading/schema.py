"""Shared schemas and I/O helpers for deterministic observability grading."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

TaskCategory = Literal[
    "promql",
    "logql",
    "traceql",
    "dashboards",
    "incident_rca",
    "error_recovery",
]

ALL_CATEGORIES: tuple[TaskCategory, ...] = (
    "promql",
    "logql",
    "traceql",
    "dashboards",
    "incident_rca",
    "error_recovery",
)


@dataclass
class CheckResult:
    """Outcome of a single deterministic check."""

    name: str
    passed: bool
    message: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ToolCallRecord:
    """Single recorded MCP tool invocation inside a MockGrafanaMCP session."""

    tool_name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    is_error: bool = False
    error_kind: str | None = None
    step: int = 0


@dataclass
class EvalTask:
    """Definition of a deterministic text-only observability evaluation task."""

    id: str
    category: TaskCategory
    title: str
    prompt: str
    grader: Callable[[str, Any], list[CheckResult]]
    split: str = "eval"
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    expected_tools: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AttemptResult:
    """Result of one rollout attempt on an EvalTask."""

    task_id: str
    category: TaskCategory
    attempt: int
    passed: bool
    checks: list[CheckResult]
    final_answer: str
    steps: int
    tool_calls: int
    tool_errors: int
    tool_errors_recovered: int
    latency_s: float
    prompt_tokens: int
    completion_tokens: int
    stop_reason: str = "stop"
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "category": self.category,
            "attempt": self.attempt,
            "passed": self.passed,
            "checks": [c.to_dict() for c in self.checks],
            "final_answer": self.final_answer,
            "steps": self.steps,
            "tool_calls": self.tool_calls,
            "tool_errors": self.tool_errors,
            "tool_errors_recovered": self.tool_errors_recovered,
            "latency_s": round(self.latency_s, 4),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "stop_reason": self.stop_reason,
            "error": self.error,
        }


@dataclass
class CategorySummary:
    """Aggregated deterministic metrics for one task category."""

    category: str
    tasks: int
    attempts: int
    passed_attempts: int
    pass_at_1: float
    pass_pow_k: float
    avg_latency_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "tasks": self.tasks,
            "attempts": self.attempts,
            "passed_attempts": self.passed_attempts,
            "pass_at_1": round(self.pass_at_1, 4),
            "pass_pow_k": round(self.pass_pow_k, 4),
            "avg_latency_s": round(self.avg_latency_s, 4),
        }


@dataclass
class HarnessReport:
    """Full benchmark report emitted by neutrino_o11y.grading.harness."""

    label: str
    model: str
    base_url: str
    k: int
    max_steps: int
    total_tasks: int
    total_attempts: int
    passed_attempts: int
    pass_at_1: float
    pass_pow_k: float
    tool_error_recovery_rate: float | None
    total_tool_errors: int
    recovered_tool_errors: int
    avg_latency_s: float
    avg_steps: float
    total_prompt_tokens: int
    total_completion_tokens: int
    tokens_per_sec: float
    per_category: dict[str, CategorySummary]
    results: list[AttemptResult]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "model": self.model,
            "base_url": self.base_url,
            "k": self.k,
            "max_steps": self.max_steps,
            "total_tasks": self.total_tasks,
            "total_attempts": self.total_attempts,
            "passed_attempts": self.passed_attempts,
            "pass_at_1": round(self.pass_at_1, 4),
            "pass_pow_k": round(self.pass_pow_k, 4),
            "tool_error_recovery_rate": (
                round(self.tool_error_recovery_rate, 4)
                if self.tool_error_recovery_rate is not None
                else None
            ),
            "total_tool_errors": self.total_tool_errors,
            "recovered_tool_errors": self.recovered_tool_errors,
            "avg_latency_s": round(self.avg_latency_s, 4),
            "avg_steps": round(self.avg_steps, 4),
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "tokens_per_sec": round(self.tokens_per_sec, 2),
            "per_category": {k: v.to_dict() for k, v in self.per_category.items()},
            "results": [r.to_dict() for r in self.results],
            "metadata": self.metadata,
        }


def make_trajectory_record(
    *,
    record_id: str,
    source: str,
    task_category: str,
    tools: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    passed: bool | None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a record conforming to the shared JSONL trajectory schema."""
    return {
        "id": record_id,
        "source": source,
        "task_category": task_category,
        "tools": tools,
        "messages": messages,
        "passed": passed,
        "metadata": metadata or {},
    }


def write_trajectory_jsonl(path: str | Path, records: list[dict[str, Any]]) -> Path:
    """Write trajectory records to JSONL."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out


def read_trajectory_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read trajectory records from JSONL."""
    inp = Path(path)
    rows: list[dict[str, Any]] = []
    with inp.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def render_markdown_summary(report: HarnessReport) -> str:
    """Render a concise Markdown summary table for a HarnessReport."""
    err_rate = (
        f"{report.tool_error_recovery_rate * 100:.1f}% "
        f"({report.recovered_tool_errors}/{report.total_tool_errors})"
        if report.tool_error_recovery_rate is not None
        else "n/a (0 errors)"
    )
    lines = [
        f"## Benchmark Report: {report.label}",
        "",
        f"- **Model**: `{report.model}`",
        f"- **Base URL**: `{report.base_url}`",
        f"- **Tasks**: {report.total_tasks} (k={report.k}, max_steps={report.max_steps})",
        f"- **Pass@1**: {report.pass_at_1 * 100:.1f}% ({report.passed_attempts}/{report.total_attempts})",
        f"- **Pass^{report.k}**: {report.pass_pow_k * 100:.1f}%",
        f"- **Tool-Error Recovery**: {err_rate}",
        f"- **Avg Latency / Attempt**: {report.avg_latency_s:.2f}s",
        f"- **Avg Steps / Attempt**: {report.avg_steps:.2f}",
        f"- **Tokens/sec**: {report.tokens_per_sec:.1f}",
        "",
        "| Category | Tasks | Pass@1 | Pass^k | Avg Latency (s) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for cat in ALL_CATEGORIES:
        if cat in report.per_category:
            cs = report.per_category[cat]
            lines.append(
                f"| `{cat}` | {cs.tasks} | {cs.pass_at_1 * 100:.1f}% | "
                f"{cs.pass_pow_k * 100:.1f}% | {cs.avg_latency_s:.2f} |"
            )
    for cat, cs in report.per_category.items():
        if cat not in ALL_CATEGORIES:
            lines.append(
                f"| `{cat}` | {cs.tasks} | {cs.pass_at_1 * 100:.1f}% | "
                f"{cs.pass_pow_k * 100:.1f}% | {cs.avg_latency_s:.2f} |"
            )
    lines.append("")
    failed = [r for r in report.results if not r.passed]
    if failed:
        lines.append("### Failed Attempts")
        lines.append("")
        for r in failed:
            reasons = [f"{c.name}: {c.message}" for c in r.checks if not c.passed]
            reason_str = "; ".join(reasons) if reasons else (r.error or "unknown failure")
            lines.append(f"- `{r.task_id}` (attempt {r.attempt}): {reason_str}")
        lines.append("")
    return "\n".join(lines)
