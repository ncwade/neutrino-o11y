"""Cross-component integration tests for gateway, grading harness, trajectories, and anti-leakage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from neutrino_o11y.gateway.knowledge_base import DEFAULT_CHUNKS
from neutrino_o11y.gateway.proxy import ProxyConfig, create_app
from neutrino_o11y.gateway.rag import RAG_MARKER
from neutrino_o11y.gateway.trajectory import (
    TrajectoryLogger,
    read_trajectories,
    to_atif_v1_7,
)
from neutrino_o11y.grading import (
    EVAL_CATALOG,
    EVAL_DATASOURCE_UIDS,
    MockGrafanaMCP,
    read_trajectory_jsonl,
    run_benchmark,
)
from neutrino_o11y.grading.tasks.catalog import get_tasks

# Eval domain inventory posted by grader (#6)
EVAL_SERVICES = ("checkout", "payments", "inventory", "api-gateway")
EVAL_NAMESPACES = ("prod-commerce", "prod-edge")
EVAL_DASHBOARD_UIDS = (
    "commerce-overview",
    "payments-slo",
    "checkout-latency-fixed",
    "inventory-health",
)
EVAL_TRACE_IDS = (
    "tr-chk-oom-001",
    "tr-chk-pay-001",
    "tr-e2e-001",
    "tr-e2e-002",
    "tr-inv-ok-001",
    "tr-inv-dl-001",
)
EVAL_ALERTS = (
    "CheckoutHighErrorRate",
    "PaymentsDBPoolExhausted",
    "CheckoutPodOOMKilled",
    "APIGatewayHighLatency",
)
EVAL_DATASOURCES = tuple(EVAL_DATASOURCE_UIDS)


def _make_messy_upstream(captured_requests: list[dict[str, Any]]) -> httpx.MockTransport:
    """Mock upstream emitting <think> blocks and inline <tool_call> XML with JSON quirks."""
    scripts: dict[str, list[str]] = {
        "eval-promql-01": [
            (
                "<think>I should query checkout HTTP request rate with rate()[5m].</think>\n"
                '<tool_call>{"name": "query_prometheus", "arguments": {"expr": "sum(rate(http_requests_total{service=\\"checkout\\"}[5m]))",}}</tool_call>'
            ),
            "<think>Got 120.0 req/s from Prometheus.</think>Total checkout request rate over 5m is 120.0 req/s.",
        ],
        "eval-err-01": [
            '<tool_call>{"name": "query_prometheus", "arguments": {"expr": "sum(rate(http_req_count_total{service=\\"checkout\\"}[5m]))"}}</tool_call>',
            '<tool_call>{"name": "list_prometheus_metric_names", "arguments": {"regex": "http_req"}}</tool_call>',
            '<tool_call>{"name": "query_prometheus", "arguments": {"expr": "sum(rate(http_requests_total{service=\\"checkout\\"}[5m]))"}}</tool_call>',
            "<think>Recovered cleanly.</think>Recovered from invalid metric http_req_count_total; checkout rate via http_requests_total is 120.0 req/s.",
        ],
    }
    cursors: dict[str, int] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={"object": "list", "data": [{"id": "neutrino-2", "object": "model"}]},
            )
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            captured_requests.append(body)
            msgs = body.get("messages") or []
            user_text = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
            task_id = next((t.id for t in EVAL_CATALOG if t.prompt in user_text), "eval-promql-01")
            if not any(m.get("role") == "tool" for m in msgs):
                cursors[task_id] = 0
            idx = cursors.get(task_id, 0)
            cursors[task_id] = idx + 1
            seq = scripts[task_id]
            content = seq[min(idx, len(seq) - 1)]
            return httpx.Response(
                200,
                json={
                    "id": f"chatcmpl-{task_id}-{idx}",
                    "model": "neutrino-2",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 80, "completion_tokens": 24, "total_tokens": 104},
                },
            )
        return httpx.Response(404, json={"error": "not found"})

    return httpx.MockTransport(handler)


def test_gateway_proxy_and_grading_harness_end_to_end(tmp_path: Path) -> None:
    captured: list[dict[str, Any]] = []
    proxy_log = tmp_path / "proxy_trajs.jsonl"
    harness_log = tmp_path / "harness_trajs.jsonl"
    cfg = ProxyConfig(
        upstream_base_url="http://mock-upstream/v1",
        rag_enabled=True,
        strip_think=True,
        extract_inline_tool_calls=True,
        trajectory_log_path=str(proxy_log),
    )
    app = create_app(cfg, transport=_make_messy_upstream(captured))
    seen_headers: list[dict[str, str]] = []

    with TestClient(app) as client:
        # /health and /v1/models
        h = client.get("/health?deep=true")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert h.json()["upstream_reachable"] is True

        models = client.get("/v1/models")
        assert models.status_code == 200
        assert models.json()["data"][0]["id"] == "neutrino-2"

        def chat_fn(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
            r = client.post(
                "/v1/chat/completions",
                json={"model": "neutrino-2", "messages": messages, "tools": tools},
            )
            assert r.status_code == 200, r.text
            seen_headers.append(
                {
                    "rag_chunks": r.headers.get("x-neutrino-rag-chunks", ""),
                    "error_recovery": r.headers.get("x-neutrino-error-recovery", ""),
                }
            )
            return r.json()

        report = run_benchmark(
            chat_fn=chat_fn,
            base_url="testclient://gateway",
            model="neutrino-2",
            label="e2e-gateway",
            tasks_selector="eval-promql-01,eval-err-01",
            k=1,
            max_steps=6,
            save_trajectories=harness_log,
        )

    # Both tasks pass despite upstream emitting <think> + inline <tool_call> + trailing comma
    assert report.total_tasks == 2
    assert report.passed_attempts == 2, [
        (r.task_id, [c.message for c in r.checks if not c.passed]) for r in report.results
    ]
    assert report.pass_at_1 == 1.0
    assert report.tool_error_recovery_rate == 1.0
    assert report.total_tool_errors == 1
    assert report.recovered_tool_errors == 1

    # Verify no <think> tag leaked into final answers
    for res in report.results:
        assert "<think>" not in res.final_answer.lower()
        assert "</think>" not in res.final_answer.lower()

    # Verify RAG context was injected into the first user message while keeping system untouched
    assert captured
    for req in captured:
        sys_contents = " ".join(
            str(m.get("content", "")) for m in req["messages"] if m.get("role") in ("system", "developer")
        )
        assert RAG_MARKER not in sys_contents
        first_user = next(str(m.get("content", "")) for m in req["messages"] if m.get("role") == "user")
        assert RAG_MARKER in first_user

    # Verify dynamic error-recovery RAG triggered after MockGrafanaMCP returned an error
    assert any(h["error_recovery"] == "true" and h["rag_chunks"] for h in seen_headers)

    # Verify proxy logged trajectories are readable with shared schema
    proxy_records = read_trajectories(proxy_log)
    assert len(proxy_records) == len(captured)
    for rec in proxy_records:
        d = rec.to_dict()
        assert set(d.keys()) == {"id", "source", "task_category", "tools", "messages", "passed", "metadata"}

    # Verify harness trajectories are readable by gateway's reader & ATIF-v1.7 exporter
    harness_rows = read_trajectory_jsonl(harness_log)
    assert len(harness_rows) == 2
    gw_records = read_trajectories(harness_log)
    for rec in gw_records:
        atif = to_atif_v1_7(rec, model_name="neutrino-2")
        assert atif["schema_version"] == "ATIF-v1.7"
        assert atif["final_metrics"]["passed"] is True
        assert len(atif["steps"]) >= 2


def test_shared_trajectory_schema_roundtrip(tmp_path: Path) -> None:
    """Ensure gateway TrajectoryLogger writes rows compatible with grading.read_trajectory_jsonl."""
    path = tmp_path / "shared.jsonl"
    logger = TrajectoryLogger(path)
    mcp = MockGrafanaMCP()
    logger.append(
        {
            "id": "roundtrip-01",
            "source": "integration_test",
            "task_category": "promql",
            "tools": mcp.get_tools()[:1],
            "messages": [
                {"role": "user", "content": "Check metrics"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "list_datasources", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "name": "list_datasources", "content": "[]"},
                {"role": "assistant", "content": "Done."},
            ],
            "passed": True,
            "metadata": {"model": "test-model"},
        }
    )
    rows = read_trajectory_jsonl(path)
    assert len(rows) == 1
    assert rows[0]["id"] == "roundtrip-01"
    recs = read_trajectories(path)
    atif = to_atif_v1_7(recs[0])
    assert atif["schema_version"] == "ATIF-v1.7"
    assert any(s.get("observation") for s in atif["steps"])


def test_gateway_kb_zero_eval_leakage() -> None:
    """Confirm gateway curated RAG chunks do not leak grader eval fixtures."""
    forbidden_exact = (
        EVAL_NAMESPACES
        + EVAL_DASHBOARD_UIDS
        + EVAL_TRACE_IDS
        + EVAL_ALERTS
        + EVAL_DATASOURCES
    )
    # Check service names as standalone tokens / label values to avoid false positives on generic words
    forbidden_services = tuple(f'service="{s}"' for s in EVAL_SERVICES) + tuple(
        f'service.name="{s}"' for s in EVAL_SERVICES
    )
    for chunk in DEFAULT_CHUNKS:
        blob = f"{chunk.title}\n{chunk.content}\n{' '.join(chunk.keywords)}"
        for token in forbidden_exact:
            assert token not in blob, f"Eval fixture {token!r} leaked into KB chunk {chunk.id}"
        for pat in forbidden_services:
            assert pat not in blob, f"Eval service pattern {pat!r} leaked into KB chunk {chunk.id}"
    assert len(get_tasks("all")) == len(EVAL_CATALOG) >= 24
