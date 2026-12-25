"""Deterministic multi-turn observability evaluation harness CLI.

Usage:
  python -m neutrino_o11y.grading.harness \
    --base-url http://127.0.0.1:8080/v1 \
    --model neutrino-2 \
    --api-key local \
    --output reports/neutrino2_rag.json \
    [--k 1] [--tasks all|<csv>] [--max-steps 8] \
    [--save-trajectories path.jsonl] [--label name]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import httpx

from neutrino_o11y.grading.schema import (
    ALL_CATEGORIES,
    AttemptResult,
    CategorySummary,
    HarnessReport,
    make_trajectory_record,
    render_markdown_summary,
    write_trajectory_jsonl,
)
from neutrino_o11y.grading.tasks.catalog import get_tasks
from neutrino_o11y.grading.tasks.mock_mcp import MockGrafanaMCP

SYSTEM_PROMPT = (
    "You are an expert SRE and observability engineer with access to Grafana MCP tools "
    "(Prometheus, Loki, Tempo, Dashboards, Alerts). Always verify facts using the tools "
    "before answering. If a tool returns an error, inspect the error, call discovery tools "
    "(list_datasources, list_prometheus_metric_names, list_loki_label_names, search_traces), "
    "fix your query, and retry. Keep final answers concise and include exact numbers, IDs, "
    "and service/pod names verified from tool outputs."
)

ChatCompletionFn = Callable[[list[dict[str, Any]], list[dict[str, Any]]], dict[str, Any]]


def _estimate_tokens(text: str) -> int:
    return max(1, len(text or "") // 4) if text else 0


def _compute_tool_error_recovery(mcp: MockGrafanaMCP) -> tuple[int, int]:
    """Return (total_tool_errors, recovered_tool_errors) for a single attempt.

    An error on tool T at index i is considered recovered if there exists a later
    successful call (is_error=False) to tool T OR to a valid sibling recovery flow
    (for list_* discovery + retry).
    """
    history = mcp.call_history
    total_errors = 0
    recovered = 0
    for idx, rec in enumerate(history):
        if not rec.is_error:
            continue
        total_errors += 1
        later_same_ok = any(
            (not later.is_error and later.tool_name == rec.tool_name)
            for later in history[idx + 1 :]
        )
        if later_same_ok:
            recovered += 1
    return total_errors, recovered


def _parse_tool_call_args(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            return {}
        try:
            parsed = json.loads(s)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except json.JSONDecodeError:
            return {}
    return {}


def make_openai_http_client(
    *,
    base_url: str,
    model: str,
    api_key: str,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    timeout_s: float = 120.0,
) -> ChatCompletionFn:
    """Create a callable hitting any OpenAI-compatible /v1/chat/completions endpoint."""
    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = f"{endpoint}/chat/completions"

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key or 'local'}",
    }

    def _call(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        with httpx.Client(timeout=timeout_s) as client:
            resp = client.post(endpoint, headers=headers, json=payload)
            resp.raise_for_status()
            return resp.json()

    return _call


def run_benchmark(
    *,
    chat_fn: ChatCompletionFn,
    base_url: str = "in-process",
    model: str = "oracle",
    label: str = "run",
    tasks_selector: str = "all",
    k: int = 1,
    max_steps: int = 8,
    save_trajectories: str | Path | None = None,
) -> HarnessReport:
    """Execute the deterministic benchmark across selected tasks and k attempts."""
    tasks = get_tasks(tasks_selector)
    all_attempts: list[AttemptResult] = []
    trajectories: list[dict[str, Any]] = []
    total_gen_time_s = 0.0
    total_completion_tokens = 0
    total_prompt_tokens = 0
    total_tool_errors = 0
    total_recovered_errors = 0

    for task in tasks:
        for attempt_idx in range(1, k + 1):
            mcp = MockGrafanaMCP()
            tools = mcp.get_tools()
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": task.prompt},
            ]

            t_start = time.perf_counter()
            attempt_prompt_tok = 0
            attempt_comp_tok = 0
            final_answer = ""
            stop_reason = "max_steps"
            error_msg: str | None = None
            steps_taken = 0

            for step in range(1, max_steps + 1):
                steps_taken = step
                g0 = time.perf_counter()
                try:
                    resp = chat_fn(messages, tools)
                except Exception as exc:
                    error_msg = f"model_call_failed: {exc}"
                    stop_reason = "error"
                    total_gen_time_s += time.perf_counter() - g0
                    break
                total_gen_time_s += time.perf_counter() - g0

                usage = resp.get("usage") or {}
                choices = resp.get("choices") or []
                if not choices:
                    error_msg = "empty choices in model response"
                    stop_reason = "error"
                    break
                msg = choices[0].get("message") or {}
                finish = choices[0].get("finish_reason") or "stop"
                content = msg.get("content") or ""
                if isinstance(content, list):
                    content = " ".join(str(p.get("text", p)) if isinstance(p, dict) else str(p) for p in content)
                tool_calls = msg.get("tool_calls") or []

                pt = usage.get("prompt_tokens")
                ct = usage.get("completion_tokens")
                attempt_prompt_tok += int(pt) if isinstance(pt, (int, float)) and pt > 0 else _estimate_tokens(json.dumps(messages))
                attempt_comp_tok += int(ct) if isinstance(ct, (int, float)) and ct > 0 else _estimate_tokens(content + json.dumps(tool_calls))

                assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
                if tool_calls:
                    assistant_msg["tool_calls"] = tool_calls
                messages.append(assistant_msg)

                if not tool_calls:
                    final_answer = content
                    stop_reason = finish
                    break

                for idx_tc, tc in enumerate(tool_calls):
                    tc_id = tc.get("id") or f"call_{step}_{idx_tc}"
                    fn_obj = tc.get("function") or {}
                    fn_name = str(fn_obj.get("name") or "")
                    fn_args = _parse_tool_call_args(fn_obj.get("arguments"))
                    tool_res = mcp.execute_tool(fn_name, fn_args, step=step)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "name": fn_name,
                            "content": json.dumps(tool_res, ensure_ascii=False),
                        }
                    )
            else:
                # Hit max_steps while still emitting tool calls; capture last assistant text if any
                for m in reversed(messages):
                    if m.get("role") == "assistant" and m.get("content"):
                        final_answer = str(m["content"])
                        break

            elapsed_s = time.perf_counter() - t_start
            checks = task.grader(final_answer, mcp)
            passed = all(c.passed for c in checks) if error_msg is None else False
            n_err, n_rec = _compute_tool_error_recovery(mcp)

            total_prompt_tokens += attempt_prompt_tok
            total_completion_tokens += attempt_comp_tok
            total_tool_errors += n_err
            total_recovered_errors += n_rec

            all_attempts.append(
                AttemptResult(
                    task_id=task.id,
                    category=task.category,
                    attempt=attempt_idx,
                    passed=passed,
                    checks=checks,
                    final_answer=final_answer,
                    steps=steps_taken,
                    tool_calls=len(mcp.call_history),
                    tool_errors=n_err,
                    tool_errors_recovered=n_rec,
                    latency_s=elapsed_s,
                    prompt_tokens=attempt_prompt_tok,
                    completion_tokens=attempt_comp_tok,
                    stop_reason=stop_reason,
                    error=error_msg,
                )
            )

            if save_trajectories is not None:
                trajectories.append(
                    make_trajectory_record(
                        record_id=f"{label}:{task.id}:a{attempt_idx}",
                        source=f"harness:{label}",
                        task_category=task.category,
                        tools=tools,
                        messages=messages,
                        passed=passed,
                        metadata={
                            "model": model,
                            "task_id": task.id,
                            "attempt": attempt_idx,
                            "split": task.split,
                            "steps": steps_taken,
                            "tool_calls": len(mcp.call_history),
                            "tool_errors": n_err,
                            "tool_errors_recovered": n_rec,
                            "latency_s": round(elapsed_s, 4),
                            "failed_checks": [c.name for c in checks if not c.passed],
                        },
                    )
                )

    if save_trajectories is not None:
        write_trajectory_jsonl(save_trajectories, trajectories)

    # Aggregate Pass@1 (mean attempt success per task), Pass^k (all k attempts pass per task)
    by_task: dict[str, list[AttemptResult]] = defaultdict(list)
    by_cat: dict[str, list[AttemptResult]] = defaultdict(list)
    for r in all_attempts:
        by_task[r.task_id].append(r)
        by_cat[r.category].append(r)

    task_pass_at_1 = [sum(1 for a in rs if a.passed) / len(rs) for rs in by_task.values()]
    task_pass_pow_k = [1.0 if all(a.passed for a in rs) else 0.0 for rs in by_task.values()]
    overall_pass_at_1 = sum(task_pass_at_1) / len(task_pass_at_1) if task_pass_at_1 else 0.0
    overall_pass_pow_k = sum(task_pass_pow_k) / len(task_pass_pow_k) if task_pass_pow_k else 0.0

    per_category: dict[str, CategorySummary] = {}
    ordered_cats = list(ALL_CATEGORIES) + [c for c in by_cat if c not in ALL_CATEGORIES]
    for cat in ordered_cats:
        rs = by_cat.get(cat)
        if not rs:
            continue
        cat_tasks: dict[str, list[AttemptResult]] = defaultdict(list)
        for r in rs:
            cat_tasks[r.task_id].append(r)
        c_p1 = sum(sum(1 for a in trs if a.passed) / len(trs) for trs in cat_tasks.values()) / len(cat_tasks)
        c_pk = sum(1.0 if all(a.passed for a in trs) else 0.0 for trs in cat_tasks.values()) / len(cat_tasks)
        per_category[cat] = CategorySummary(
            category=cat,
            tasks=len(cat_tasks),
            attempts=len(rs),
            passed_attempts=sum(1 for r in rs if r.passed),
            pass_at_1=c_p1,
            pass_pow_k=c_pk,
            avg_latency_s=sum(r.latency_s for r in rs) / len(rs),
        )

    total_attempts = len(all_attempts)
    err_recovery_rate = (
        total_recovered_errors / total_tool_errors if total_tool_errors > 0 else None
    )
    tok_per_sec = total_completion_tokens / total_gen_time_s if total_gen_time_s > 0 else 0.0

    return HarnessReport(
        label=label,
        model=model,
        base_url=base_url,
        k=k,
        max_steps=max_steps,
        total_tasks=len(tasks),
        total_attempts=total_attempts,
        passed_attempts=sum(1 for r in all_attempts if r.passed),
        pass_at_1=overall_pass_at_1,
        pass_pow_k=overall_pass_pow_k,
        tool_error_recovery_rate=err_recovery_rate,
        total_tool_errors=total_tool_errors,
        recovered_tool_errors=total_recovered_errors,
        avg_latency_s=sum(r.latency_s for r in all_attempts) / total_attempts if total_attempts else 0.0,
        avg_steps=sum(r.steps for r in all_attempts) / total_attempts if total_attempts else 0.0,
        total_prompt_tokens=total_prompt_tokens,
        total_completion_tokens=total_completion_tokens,
        tokens_per_sec=tok_per_sec,
        per_category=per_category,
        results=all_attempts,
        metadata={"split": "eval", "tasks_selector": tasks_selector},
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Deterministic Observability Grading Harness")
    p.add_argument("--base-url", required=True, help="OpenAI-compatible base URL (e.g. http://127.0.0.1:8080/v1)")
    p.add_argument("--model", required=True, help="Model identifier")
    p.add_argument("--api-key", default="local", help="API key (default: local)")
    p.add_argument("--output", required=True, help="Path to write JSON report")
    p.add_argument("--markdown-output", default=None, help="Optional path to write Markdown summary table")
    p.add_argument("--k", type=int, default=1, help="Number of attempts per task (Pass^k)")
    p.add_argument("--tasks", default="all", help="all or comma-separated task IDs / categories")
    p.add_argument("--max-steps", type=int, default=8, help="Max model turns per task attempt")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    p.add_argument("--max-tokens", type=int, default=1024, help="Max completion tokens per turn")
    p.add_argument("--timeout", type=float, default=120.0, help="HTTP request timeout seconds")
    p.add_argument("--save-trajectories", default=None, help="Optional JSONL path to save full trajectories")
    p.add_argument("--label", default=None, help="Human-readable label for this benchmark run")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    label = args.label or args.model
    chat_fn = make_openai_http_client(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout_s=args.timeout,
    )
    report = run_benchmark(
        chat_fn=chat_fn,
        base_url=args.base_url,
        model=args.model,
        label=label,
        tasks_selector=args.tasks,
        k=args.k,
        max_steps=args.max_steps,
        save_trajectories=args.save_trajectories,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    md = render_markdown_summary(report)
    if args.markdown_output:
        md_path = Path(args.markdown_output)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md, encoding="utf-8")

    print(md)
    print(f"Saved JSON report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
