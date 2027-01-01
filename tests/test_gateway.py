"""Unit tests for the Neutrino-2 Observability Gateway."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path

import httpx
import pytest

from neutrino_o11y.gateway.knowledge_base import DEFAULT_CHUNKS
from neutrino_o11y.gateway.mcp_client import mcp_tool_to_openai, run_agent_loop
from neutrino_o11y.gateway.normalizer import (
    extract_text_tool_calls,
    normalize_chat_completion,
    normalize_tool_call,
    repair_json_string,
    strip_thinking,
)
from neutrino_o11y.gateway.proxy import (
    ProxyConfig,
    _compact_tool_messages,
    cap_tool_content,
    compact_dashboard_tool_content,
    compact_loki_tool_content,
    compact_prometheus_tool_content,
    compact_tempo_metrics_tool_content,
    compact_tempo_tool_content,
    create_app,
)
from neutrino_o11y.gateway.rag import (
    RAG_MARKER,
    RECOVERY_HINT_MARKER,
    HybridRAGRetriever,
    detect_error_context,
    detect_tool_message_error,
    detect_trailing_tool_error,
    format_rag_context,
    inject_rag_context,
)
from neutrino_o11y.gateway.trajectory import (
    TrajectoryLogger,
    TrajectoryRecord,
    read_trajectories,
    to_atif_v1_7,
)


def test_knowledge_base_covers_all_domains() -> None:
    domains = {c.domain for c in DEFAULT_CHUNKS}
    assert {"promql", "logql", "traceql", "dashboard", "mcp", "error_recovery"} <= domains
    assert any(c.is_recovery for c in DEFAULT_CHUNKS)
    ids = {c.id for c in DEFAULT_CHUNKS}
    assert len(DEFAULT_CHUNKS) == 25
    assert "dashboard-checklist" in ids
    assert "mcp-rca-stop-rule" in ids
    assert "logql-exact-counts-vs-raw-logs" not in ids
    assert "tempo-trace-id-and-ms-units" not in ids
    assert "dashboard-preserve-existing-panels" not in ids
    # Ensure no eval service/fixture names leak into the general KB.
    all_text = " ".join(f"{c.title} {c.content} {' '.join(c.keywords)}" for c in DEFAULT_CHUNKS).lower()
    for forbidden in (
        "checkout",
        "payments",
        "inventory",
        "api-gateway",
        "prod-commerce",
        "prod-edge",
        "prom-prod-main",
        "loki-prod-main",
        "tempo-prod-main",
        "commerce-overview",
        "tr-chk-",
        "eval-",
        "o11y-bench",
        "cache-refresh-lag",
        "service-overview",
    ):
        assert forbidden not in all_text


def test_rag_retrieval_ranks_relevant_domains() -> None:
    rag = HybridRAGRetriever()

    prom_res = rag.retrieve("compute p99 latency with histogram_quantile and rate", top_k=3)
    assert prom_res
    assert prom_res[0].chunk.id == "promql-histogram-quantile"

    log_res = rag.retrieve("loki logql json parser unwrap latency", top_k=3)
    assert log_res
    assert any(r.chunk.domain == "logql" for r in log_res)

    trace_res = rag.retrieve("tempo traceql descendant >> status=error duration", top_k=3)
    assert trace_res
    assert any(r.chunk.domain == "traceql" for r in trace_res)

    dash_res = rag.retrieve("grafana dashboard fieldConfig thresholds gridPos templating", top_k=3)
    assert dash_res
    assert any(r.chunk.domain == "dashboard" for r in dash_res)


def test_rag_error_recovery_boost_and_budget() -> None:
    rag = HybridRAGRetriever()
    messages = [
        {"role": "user", "content": "Find error rate for the web service"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "query_prometheus", "arguments": '{"expr": "http_err_rate"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "query_prometheus",
            "content": '{"status": "error", "errorType": "bad_data", "error": "parse error: unexpected identifier"}',
        },
    ]
    err_ctx = detect_error_context(messages)
    assert err_ctx.is_error is True
    assert "promql" in err_ctx.domains

    results, _ = rag.retrieve_for_messages(messages, top_k=3)
    assert results
    assert results[0].chunk.is_recovery is True
    assert results[0].chunk.id == "recovery-promql-parse"

    # Strict character budget must never be exceeded.
    formatted = format_rag_context(results, error_context=err_ctx, max_chars=400)
    assert len(formatted) <= 400
    assert RAG_MARKER in formatted


def test_rag_prefix_stability_and_trailing_recovery_hint() -> None:
    """System prompt must stay untouched & byte-identical across ALL tasks and turns."""
    rag = HybridRAGRetriever()

    base_sys = "You are an SRE."
    turn1 = [
        {"role": "system", "content": base_sys},
        {"role": "user", "content": "Find p99 latency and error rate for the web service"},
    ]
    out1, res1, err1 = inject_rag_context(turn1, rag, max_chars=1800)
    assert err1.is_error is False
    assert out1[0]["content"] == base_sys
    assert RAG_MARKER not in out1[0]["content"]
    user_turn1 = out1[1]["content"]
    assert user_turn1.startswith("Find p99 latency and error rate for the web service")
    assert RAG_MARKER in user_turn1
    assert RECOVERY_HINT_MARKER not in user_turn1

    # Different task: system MUST stay 100% untouched & byte-identical for cross-task KV reuse.
    other_task = [
        {"role": "system", "content": base_sys},
        {"role": "user", "content": "Build a Grafana dashboard JSON with thresholds and gridPos"},
    ]
    out_other, _, _ = inject_rag_context(other_task, rag, max_chars=1800)
    assert out_other[0]["content"] == base_sys
    assert out_other[0]["content"] == out1[0]["content"]
    assert RAG_MARKER in out_other[1]["content"]
    assert out_other[1]["content"] != user_turn1

    # Turn 2: healthy tool response — system untouched, first user message byte-identical, no recovery hint.
    turn2 = turn1 + [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "list_prometheus_metric_names", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "list_prometheus_metric_names",
            "content": '["http_request_duration_seconds_bucket", "http_requests_total"]',
        },
    ]
    out2, _, err2 = inject_rag_context(turn2, rag, max_chars=1800)
    assert err2.is_error is False
    assert out2[0]["content"] == base_sys
    assert out2[1]["content"] == user_turn1
    assert all(RECOVERY_HINT_MARKER not in str(m.get("content", "")) for m in out2)

    # Turn 3: trailing tool error — system untouched, first user identical, hint ONLY on trailing tool msg.
    turn3 = turn2 + [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "query_prometheus", "arguments": '{"expr": "bad_metric"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_2",
            "name": "query_prometheus",
            "content": '{"status": "error", "errorType": "bad_data", "error": "parse error: unexpected identifier"}',
        },
    ]
    out3, _, err3 = inject_rag_context(turn3, rag, max_chars=1800, recovery_max_chars=500)
    assert err3.is_error is True
    assert out3[0]["content"] == base_sys
    assert out3[1]["content"] == user_turn1
    # Turns 1..4 must not contain any recovery hint.
    for prior in out3[:-1]:
        assert RECOVERY_HINT_MARKER not in str(prior.get("content", ""))
    # Trailing error tool message receives compact recovery hint.
    trailing_content = out3[-1]["content"]
    assert RECOVERY_HINT_MARKER in trailing_content
    assert "parse error: unexpected identifier" in trailing_content
    assert len(trailing_content.split(RECOVERY_HINT_MARKER, 1)[1]) <= 500
    # Idempotency check if re-injected.
    out3_again, _, _ = inject_rag_context(out3, rag, max_chars=1800, recovery_max_chars=500)
    assert out3_again[0]["content"] == base_sys
    assert out3_again[1]["content"] == user_turn1
    assert out3_again[1]["content"].count(RAG_MARKER) == 1
    assert out3_again[-1]["content"].count(RECOVERY_HINT_MARKER) == 1

    # Turn 4: subsequent healthy tool result after an error — turn 3's hint MUST stay
    # byte-for-byte identical so messages[0..k] never busts the KV prefix cache!
    turn4 = turn3 + [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_3",
                    "type": "function",
                    "function": {"name": "query_prometheus", "arguments": '{"expr": "rate(http_requests_total[5m])"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_3",
            "name": "query_prometheus",
            "content": '{"status": "success", "data": {"result": [{"value": [1700000000, "12.3"]}]}}',
        },
    ]
    t_idx, err4 = detect_trailing_tool_error(turn4)
    assert t_idx == len(turn4) - 1
    assert err4.is_error is False
    out4, _, _ = inject_rag_context(turn4, rag, max_chars=1800, recovery_max_chars=500)
    assert out4[0]["content"] == base_sys
    assert out4[1]["content"] == user_turn1
    # Exact prefix immutability: messages[0..len(out3)-1] must be byte-for-byte identical.
    assert out4[: len(out3)] == out3
    assert RECOVERY_HINT_MARKER in out4[5]["content"]
    assert RECOVERY_HINT_MARKER not in out4[-1]["content"]


def test_rag_no_false_positive_error_triggers() -> None:
    """Bare tool names, empty arrays, and normal log lines must not trigger recovery hints."""
    banned_patterns = {
        "promql",
        "logql",
        "loki",
        "pipeline",
        "traceql",
        "tempo",
        "no logs",
        "no traces",
        '"traces": []',
        '"traces":[]',
        "stream selector",
    }
    for chunk in DEFAULT_CHUNKS:
        if chunk.is_recovery:
            assert banned_patterns.isdisjoint(set(chunk.error_patterns)), (
                f"Banned non-error pattern found in {chunk.id}: {set(chunk.error_patterns) & banned_patterns}"
            )

    false_positive_msgs = [
        {"role": "tool", "name": "list_datasources", "content": '[{"uid":"ds1","type":"loki"},{"uid":"ds2","type":"tempo"}]'},
        {"role": "tool", "name": "get_dashboard_by_uid", "content": '{"dashboard":{"title":"PromQL & Loki pipeline overview"}}'},
        {"role": "tool", "name": "list_prometheus_metric_names", "content": "[]"},
        {"role": "tool", "name": "get_trace", "content": "{}"},
        {"role": "tool", "name": "query_loki_logs", "content": '{"data":{"result":[{"line":"level=error msg=timeout"}]}}'},
        {"role": "tool", "name": "search_traces", "content": '{"traces": []}'},
        {"role": "tool", "name": "list_loki_label_names", "content": "null"},
    ]
    for msg in false_positive_msgs:
        assert detect_tool_message_error(msg).is_error is False, f"False positive on {msg}"

    real_errors = [
        {"role": "tool", "name": "query_loki_logs", "content": "parse error at line 1, col 5"},
        {"role": "tool", "name": "query_prometheus", "content": '{"status":"error","errorType":"bad_data","error":"unknown function"}'},
        {"role": "tool", "name": "search_traces", "content": "unknown intrinsic foo"},
        {"role": "tool", "name": "update_dashboard", "content": "validation error: missing field title"},
    ]
    for msg in real_errors:
        assert detect_tool_message_error(msg).is_error is True, f"Missed real error on {msg}"


def test_compact_prometheus_tool_content_shapes_peak_nan_and_idempotency() -> None:
    # 360-point range series with a single spike at index 173.
    base_ts = 1798206480.0
    vals = [[base_ts + i * 60, "0"] for i in range(360)]
    vals[10] = [base_ts + 10 * 60, "1.5"]
    vals[173] = [base_ts + 173 * 60, "42.5"]
    vals[250] = [base_ts + 250 * 60, "3.0"]
    vals[359] = [base_ts + 359 * 60, "0.5"]

    raw_data_list = json.dumps({"data": [{"metric": {"service": "web"}, "values": vals}]}, separators=(",", ":"))
    comp = compact_prometheus_tool_content(raw_data_list, max_points=20, max_sample=12)
    assert len(comp) < len(raw_data_list) * 0.2  # >80% reduction
    parsed = json.loads(comp)
    ser = parsed["data"][0]
    assert ser["metric"] == {"service": "web"}
    assert ser["n"] == 360
    assert ser["start"] == vals[0][0]
    assert ser["end"] == vals[-1][0]
    assert ser["last"] == 0.5
    assert ser["min"] == 0.0
    assert ser["max"] == 42.5
    assert ser["max_ts"] == vals[173][0]
    assert ser["nonzero_n"] == 4
    assert len(ser["sample"]) <= 12
    # Must preserve first, peak, and last.
    sample_ts = [p[0] for p in ser["sample"]]
    assert vals[0][0] in sample_ts
    assert vals[173][0] in sample_ts
    assert vals[359][0] in sample_ts
    # Idempotency check.
    assert compact_prometheus_tool_content(comp, max_points=20, max_sample=12) == comp

    # {"data": {"result": [...]}} shape.
    raw_prom_http = json.dumps(
        {"status": "success", "data": {"resultType": "matrix", "result": [{"metric": {"job": "api"}, "values": vals}]}},
        separators=(",", ":"),
    )
    comp_http = compact_prometheus_tool_content(raw_prom_http, max_points=20, max_sample=12)
    parsed_http = json.loads(comp_http)
    assert parsed_http["status"] == "success"
    assert parsed_http["data"]["resultType"] == "matrix"
    assert parsed_http["data"]["result"][0]["max"] == 42.5

    # Bare list shape + NaN/Inf safety.
    nan_vals = [[base_ts + i, "NaN"] for i in range(25)]
    nan_vals[5] = [base_ts + 5, "Inf"]
    nan_vals[12] = [base_ts + 12, "7.0"]
    nan_vals[24] = [base_ts + 24, "-Inf"]
    raw_bare = json.dumps([{"metric": {"k": "v"}, "values": nan_vals}], separators=(",", ":"))
    comp_bare = compact_prometheus_tool_content(raw_bare, max_points=20, max_sample=8)
    s_nan = json.loads(comp_bare)[0]
    assert s_nan["min"] == 7.0
    assert s_nan["max"] == 7.0
    assert s_nan["avg"] == 7.0
    assert s_nan["last"] is None
    assert s_nan["nonzero_n"] == 1

    # All-NaN series does not crash.
    all_nan = json.dumps([{"metric": {}, "values": [[i, "NaN"] for i in range(25)]}], separators=(",", ":"))
    s_all_nan = json.loads(compact_prometheus_tool_content(all_nan, max_points=20))[0]
    assert s_all_nan["min"] is None and s_all_nan["max"] is None and s_all_nan["avg"] is None

    # Short series <= max_points untouched byte-for-byte.
    short = json.dumps({"data": [{"metric": {"a": "b"}, "values": vals[:20]}]}, separators=(",", ":"))
    assert compact_prometheus_tool_content(short, max_points=20) == short


@pytest.mark.asyncio
async def test_proxy_semaphore_serialization_and_rag_disabled() -> None:
    in_flight = 0
    max_in_flight = 0
    captured: list[dict] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        try:
            body = json.loads(request.content.decode("utf-8"))
            captured.append(body)
            await asyncio.sleep(0.05)
            return httpx.Response(
                200,
                json={
                    "id": f"c-{len(captured)}",
                    "model": "neutrino-2",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "ok"},
                        }
                    ],
                },
            )
        finally:
            in_flight -= 1

    cfg = ProxyConfig(
        upstream_base_url="http://mock-upstream/v1",
        rag_enabled=False,
    )
    assert cfg.timeout_seconds == 600.0
    assert cfg.max_concurrent_upstream == 1
    assert cfg.compact_prom_ranges is True
    assert cfg.compact_tempo_metrics is True
    assert cfg.max_tool_chars == 48000
    assert cfg.temperature_override is None
    assert cfg.compact_loki is False
    assert cfg.compact_tempo is False
    assert cfg.compact_dashboard is False

    app = create_app(cfg, transport=httpx.MockTransport(handler))
    big_vals = [[1700000000.0 + i * 60, str(i)] for i in range(40)]
    payload = {
        "model": "neutrino-2",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Check PromQL rate"},
            {"role": "tool", "name": "query_prometheus", "content": json.dumps({"data": [{"metric": {"m": "x"}, "values": big_vals}]})},
        ],
    }

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        r1, r2 = await asyncio.gather(
            client.post("/v1/chat/completions", json=payload),
            client.post("/v1/chat/completions", json=payload),
        )
    assert r1.status_code == 200 and r2.status_code == 200
    assert max_in_flight == 1
    assert r1.headers["x-neutrino-rag-chunks"] == ""
    assert len(captured) == 2
    for req in captured:
        # RAG off -> no RAG marker injected anywhere.
        assert all(RAG_MARKER not in str(m.get("content", "")) for m in req["messages"])
        # Prometheus compactor STILL active even with RAG off!
        tool_obj = json.loads(req["messages"][2]["content"])
        assert tool_obj["data"][0]["n"] == 40
        assert tool_obj["data"][0]["max"] == 39.0


def test_rag_inject_is_idempotent() -> None:
    rag = HybridRAGRetriever()
    msgs = [
        {"role": "system", "content": "You are an SRE."},
        {"role": "user", "content": "Query Prometheus rate for http requests"},
    ]
    once, _, _ = inject_rag_context(msgs, rag, max_chars=1200)
    twice, _, _ = inject_rag_context(once, rag, max_chars=1200)
    assert once[0]["content"] == "You are an SRE."
    assert twice[0]["content"] == "You are an SRE."
    assert RAG_MARKER not in once[0]["content"]
    assert once[1]["content"].count(RAG_MARKER) == 1
    assert twice[1]["content"].count(RAG_MARKER) == 1
    assert twice[1]["content"] == once[1]["content"]
    assert twice[1]["content"].startswith("Query Prometheus rate for http requests")

    # Without a system message, no synthetic system message is prepended; RAG goes in first user message.
    no_sys = [{"role": "user", "content": "Write a LogQL query with json parser"}]
    injected, _, _ = inject_rag_context(no_sys, rag, max_chars=800)
    assert len(injected) == 1
    assert injected[0]["role"] == "user"
    assert RAG_MARKER in injected[0]["content"]


def test_normalizer_strip_think_and_json_repair() -> None:
    raw = "<think>let me reason carefully\nabout rate</think>\nThe error rate is 2.5%."
    assert strip_thinking(raw) == "The error rate is 2.5%."

    # Unclosed <think> with preamble keeps preamble.
    assert strip_thinking("Answer: 42\n<think>oops forgot to close") == "Answer: 42"

    # Fenced JSON + trailing comma.
    assert repair_json_string('```json\n{"expr": "up",}\n```') == {"expr": "up"}

    # Double-encoded JSON string.
    assert repair_json_string('"{\\"uid\\": \\"dash-1\\"}"') == {"uid": "dash-1"}


def test_normalizer_tool_call_repairs_and_inline_extraction() -> None:
    tc = normalize_tool_call(
        {
            "function": {
                "name": "update_dashboard",
                "arguments": '{"uid": "d1", "dashboard": "{\\"title\\": \\"Test\\", \\"panels\\": []}"}',
            }
        }
    )
    assert tc["id"].startswith("call_")
    assert tc["type"] == "function"
    parsed = json.loads(tc["function"]["arguments"])
    assert parsed["dashboard"] == {"title": "Test", "panels": []}

    text, calls = extract_text_tool_calls(
        '<think>need metric list</think>\n<tool_call>{"name": "list_prometheus_metric_names", "arguments": {"limit": 20}}</tool_call>'
    )
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "list_prometheus_metric_names"
    assert json.loads(calls[0]["function"]["arguments"]) == {"limit": 20}

    completion = {
        "id": "chatcmpl-1",
        "model": "neutrino-2",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": '<think>check logs</think><tool_call>{"name": "list_loki_label_names", "arguments": {}}</tool_call>',
                },
            }
        ],
    }
    norm = normalize_chat_completion(completion)
    choice = norm["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] is None
    assert choice["message"]["tool_calls"][0]["function"]["name"] == "list_loki_label_names"


def test_trajectory_logger_and_atif_export(tmp_path: Path) -> None:
    log_path = tmp_path / "traj.jsonl"
    logger = TrajectoryLogger(log_path)
    rec = TrajectoryRecord(
        id="run-1",
        source="test",
        task_category="promql",
        tools=[{"type": "function", "function": {"name": "query_prometheus"}}],
        messages=[
            {"role": "user", "content": "Check QPS"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_a",
                        "type": "function",
                        "function": {"name": "query_prometheus", "arguments": '{"expr": "up"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_a", "name": "query_prometheus", "content": '{"result": [1]}'},
            {"role": "assistant", "content": "Target is up (1)."},
        ],
        passed=True,
        metadata={"model": "neutrino-2", "latency_ms": 120.5, "total_tokens": 80},
    )
    logger.append(rec)

    loaded = read_trajectories(log_path)
    assert len(loaded) == 1
    assert loaded[0].to_dict() == rec.to_dict()

    atif = to_atif_v1_7(rec)
    assert atif["schema_version"] == "ATIF-v1.7"
    assert atif["session_id"] == "run-1"
    assert atif["agent"]["model_name"] == "neutrino-2"
    assert atif["final_metrics"]["passed"] is True
    # Tool result should be attached as observation on the agent tool_call step.
    agent_step = atif["steps"][1]
    assert agent_step["source"] == "agent"
    assert agent_step["tool_calls"][0]["function_name"] == "query_prometheus"
    assert agent_step["observation"]["results"][0]["source_call_id"] == "call_a"


@pytest.mark.asyncio
async def test_proxy_rag_normalization_and_logging(tmp_path: Path) -> None:
    captured_requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "neutrino-2"}]})
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            captured_requests.append(body)
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-test",
                    "model": "neutrino-2",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "<think>internal</think>Use histogram_quantile with sum by (le).",
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 12, "total_tokens": 62},
                },
            )
        return httpx.Response(404)

    log_path = tmp_path / "proxy_traj.jsonl"
    cfg = ProxyConfig(
        upstream_base_url="http://mock-upstream/v1",
        rag_enabled=True,
        rag_max_chars=1800,
        trajectory_log_path=str(log_path),
    )
    app = create_app(cfg, transport=httpx.MockTransport(handler))

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        h = await client.get("/health")
        assert h.status_code == 200
        assert h.json()["rag_enabled"] is True

        m = await client.get("/v1/models")
        assert m.status_code == 200
        assert m.json()["data"][0]["id"] == "neutrino-2"

        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "neutrino-2",
                "messages": [{"role": "user", "content": "Write PromQL for p99 latency using histogram_quantile"}],
            },
        )
        assert r.status_code == 200
        assert "promql-histogram-quantile" in r.headers["x-neutrino-rag-chunks"]
        data = r.json()
        assert data["choices"][0]["message"]["content"] == "Use histogram_quantile with sum by (le)."

    assert len(captured_requests) == 1
    assert len(captured_requests[0]["messages"]) == 1
    assert captured_requests[0]["messages"][0]["role"] == "user"
    assert RAG_MARKER in captured_requests[0]["messages"][0]["content"]

    logged = read_trajectories(log_path)
    assert len(logged) == 1
    assert logged[0].metadata["total_tokens"] == 62


@pytest.mark.asyncio
async def test_mcp_client_agent_loop() -> None:
    turn = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        if turn == 1:
            return httpx.Response(
                200,
                json={
                    "id": "c1",
                    "model": "neutrino-2",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "tc1",
                                        "type": "function",
                                        "function": {"name": "list_datasources", "arguments": "{}"},
                                    }
                                ],
                            },
                        }
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "c2",
                "model": "neutrino-2",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Found prometheus uid=prom."},
                    }
                ],
            },
        )

    tool = mcp_tool_to_openai(
        {"name": "list_datasources", "description": "List Grafana datasources", "inputSchema": {"type": "object"}}
    )

    async def fake_call(name: str, args: dict) -> str:
        assert name == "list_datasources"
        return json.dumps([{"uid": "prom", "type": "prometheus"}])

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        rec = await run_agent_loop(
            prompt="What datasources exist?",
            tools=[tool],
            call_tool=fake_call,
            base_url="http://mock/v1",
            model="neutrino-2",
            http_client=client,
        )

    assert rec.metadata["steps"] == 2
    assert rec.messages[-1]["content"] == "Found prometheus uid=prom."
    assert any(m.get("role") == "tool" and "prom" in m.get("content", "") for m in rec.messages)


def test_compact_loki_tool_content_shapes_truncation_and_idempotency() -> None:
    # 1. mcp-grafana data list shape (60 lines -> triggers truncation note).
    entries = [
        {
            "timestamp": f"17000000{i:02d}000000000",
            "line": (
                f'level=error service=worker msg="parse error unexpected token #{i}"'
                if i % 10 == 0
                else f'level=info service=worker msg="processed batch item {i} ok"'
            ),
            "labels": {"service": "worker", "level": "error" if i % 10 == 0 else "info"},
        }
        for i in range(60)
    ]
    raw_loki = json.dumps(
        {
            "data": entries,
            "metadata": {"linesReturned": 60, "resultsTruncated": True, "totalLinesScanned": 420},
        },
        separators=(",", ":"),
    )
    comp = compact_loki_tool_content(raw_loki, max_lines=24, max_chars=6000)
    assert len(comp) < len(raw_loki) * 0.65
    parsed = json.loads(comp)
    assert parsed["_compacted"] is True
    assert parsed["returned_lines"] == 60
    assert parsed["results_truncated"] is True
    assert len(parsed["head"]) == 8
    assert len(parsed["tail"]) == 8
    assert parsed["stream_labels"]["service"]["worker"] == 60
    assert parsed["error_patterns"]
    assert "sum(count_over_time" in parsed["_compaction_note"]
    assert "returned_lines=60" in parsed["_compaction_note"]
    # Strict idempotency.
    assert compact_loki_tool_content(comp, max_lines=24, max_chars=6000) == comp
    # Compacted Loki output containing quoted "parse error" must NOT trigger a false-positive recovery hint!
    assert detect_tool_message_error({"role": "tool", "name": "query_loki_logs", "content": comp}).is_error is False

    # 2. mcp-grafana streams shape.
    raw_streams = json.dumps(
        {
            "data": [],
            "streams": [
                {
                    "labels": {"service_name": "mailer", "level": "warn"},
                    "lines": [{"timestamp": f"1700000{i:03d}", "line": f"warn queue depth={i}"} for i in range(30)],
                }
            ],
            "metadata": {"linesReturned": 30, "resultsTruncated": True},
        },
        separators=(",", ":"),
    )
    comp_st = compact_loki_tool_content(raw_streams, max_lines=24)
    p_st = json.loads(comp_st)
    assert p_st["_compacted"] is True and p_st["returned_lines"] == 30
    assert "_compaction_note" in p_st
    assert compact_loki_tool_content(comp_st, max_lines=24) == comp_st

    # 3. Loki HTTP API {"data": {"result": [{"stream": ..., "values": [[ts, line], ...]}]}}.
    raw_http = json.dumps(
        {
            "data": {
                "result": [
                    {
                        "stream": {"job": "edge", "level": "info"},
                        "values": [[str(1700000000 + i), f"req={i} status=200 latency_ms={i * 2}"] for i in range(55)],
                    }
                ]
            }
        },
        separators=(",", ":"),
    )
    comp_http = compact_loki_tool_content(raw_http, max_lines=24)
    p_http = json.loads(comp_http)
    assert p_http["_compacted"] is True and p_http["returned_lines"] == 55
    assert "_compaction_note" in p_http
    assert compact_loki_tool_content(comp_http, max_lines=24) == comp_http

    # 4. Raw multi-line log output fallback.
    raw_text = "\n".join(
        f"2026-01-01T00:00:{i:02d}Z level=info msg=tick val={i}" for i in range(40)
    )
    comp_raw = compact_loki_tool_content(raw_text, max_lines=24)
    p_raw = json.loads(comp_raw)
    assert p_raw["_compacted"] is True and p_raw["returned_lines"] == 40
    assert compact_loki_tool_content(comp_raw, max_lines=24) == comp_raw


def test_compact_tempo_tool_content_ms_traceid_and_idempotency() -> None:
    full_hex_tid = "0123456789abcdef0123456789abcdef"

    # 1. mcp-grafana v2 get_tempo_trace with UnixNano -> exact ms conversion.
    v2_trace = json.dumps(
        {
            "status": "success",
            "metrics": {"inspectedBytes": 4096},
            "trace": {
                "traceId": full_hex_tid,
                "services": [
                    {
                        "serviceName": "edge-router",
                        "scopes": [
                            {
                                "name": "http",
                                "spans": [
                                    {
                                        "spanId": "aaa1",
                                        "name": "GET /orders",
                                        "startTimeUnixNano": "1700000000000000000",
                                        "endTimeUnixNano": "1700000001250500000",  # 1250.5 ms
                                        "attributes": {"http.method": "GET", "http.status_code": 500},
                                        "status": {"code": "ERROR", "message": "upstream failure"},
                                    }
                                ],
                            }
                        ],
                    },
                    {
                        "serviceName": "billing-db",
                        "scopes": [
                            {
                                "name": "sql",
                                "spans": [
                                    {
                                        "spanId": "bbb2",
                                        "parentSpanId": "aaa1",
                                        "name": "SELECT ledger",
                                        "startTimeUnixNano": "1700000000100000000",
                                        "endTimeUnixNano": "1700000001200000000",  # 1100.0 ms
                                        "attributes": {"db.system": "postgres", "http.status_code": 200},
                                        "status": {"code": "OK"},
                                    }
                                ],
                            }
                        ],
                    },
                ],
            },
        },
        separators=(",", ":"),
    )
    comp_v2 = compact_tempo_tool_content(v2_trace, max_spans=10)
    pv2 = json.loads(comp_v2)
    assert pv2["_compacted"] is True
    tsum = pv2["_trace_summary"]
    assert tsum["traceID"] == full_hex_tid
    assert tsum["unit"] == "ms"
    assert tsum["total_spans"] == 2
    assert tsum["root_span"]["service"] == "edge-router"
    assert tsum["root_span"]["duration_ms"] == 1250.5
    assert len(tsum["error_spans"]) == 1
    assert tsum["error_spans"][0]["status_message"] == "upstream failure"
    assert tsum["slowest_spans"][0]["duration_ms"] == 1250.5
    assert tsum["slowest_spans"][1]["duration_ms"] == 1100.0
    assert compact_tempo_tool_content(comp_v2, max_spans=10) == comp_v2

    # 2. Standard OTLP batches with base64 traceId -> decoded to exact 32-char hex verbatim.
    b64_tid = base64.b64encode(bytes.fromhex(full_hex_tid)).decode("ascii")
    otlp = json.dumps(
        {
            "batches": [
                {
                    "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "mailer"}}]},
                    "scopeSpans": [
                        {
                            "spans": [
                                {
                                    "traceId": b64_tid,
                                    "spanId": "cc",
                                    "name": "send",
                                    "startTimeUnixNano": "2000000000000000000",
                                    "endTimeUnixNano": "2000000000342125000",  # 342.125 ms
                                    "attributes": [{"key": "http.route", "value": {"stringValue": "/send"}}],
                                    "status": {"code": "STATUS_CODE_ERROR", "message": "smtp timeout"},
                                }
                            ]
                        }
                    ],
                }
            ]
        },
        separators=(",", ":"),
    )
    comp_otlp = compact_tempo_tool_content(otlp)
    po = json.loads(comp_otlp)
    assert po["_trace_summary"]["traceID"] == full_hex_tid
    assert po["_trace_summary"]["traceID_raw"] == b64_tid
    assert po["_trace_summary"]["root_span"]["duration_ms"] == 342.125
    assert po["_trace_summary"]["error_spans"][0]["status_message"] == "smtp timeout"
    assert compact_tempo_tool_content(comp_otlp) == comp_otlp

    # 3. search_tempo_traces keeps error traces + full traceIDs.
    search = json.dumps(
        {
            "traces": [
                {
                    "traceID": full_hex_tid,
                    "rootServiceName": "edge-router",
                    "rootTraceName": "POST /pay",
                    "startTimeUnixNano": "1700000000000000000",
                    "durationMs": 912,
                    "spanSet": {"spans": [{"big": "x" * 2000}], "matched": 1},
                    "serviceStats": {"edge-router": {"spanCount": 4, "errorCount": 1}},
                }
            ],
            "metrics": {"totalBlocks": 2},
        },
        separators=(",", ":"),
    )
    comp_s = compact_tempo_tool_content(search)
    assert len(comp_s) < len(search) * 0.4
    ps = json.loads(comp_s)
    assert ps["_trace_summary"]["kind"] == "search_traces"
    assert ps["_trace_summary"]["error_traces"] == 1
    assert ps["_trace_summary"]["traces"][0]["traceID"] == full_hex_tid
    assert ps["_trace_summary"]["traces"][0]["duration_ms"] == 912.0
    assert compact_tempo_tool_content(comp_s) == comp_s


def test_compact_dashboard_tool_content_preserves_structure_and_idempotency() -> None:
    def _make_panel(pid: int, y: int, h: int) -> dict:
        return {
            "id": pid,
            "title": f"Panel {pid}",
            "type": "timeseries",
            "gridPos": {"x": 0, "y": y, "w": 24, "h": h},
            "datasource": {"type": "prometheus", "uid": "prom-main"},
            "targets": [{"refId": "A", "expr": f"rate(metric_{pid}[5m])"}],
            "overrides": [],
            "links": [],
            "transformations": [],
            "options": {
                "tooltip": {"mode": "multi", "sort": "desc", "padding": "x" * 400},
                "legend": {"displayMode": "table", "placement": "bottom", "calcs": ["mean", "max", "last"]},
                "orientation": "horizontal",
            },
            "fieldConfig": {
                "defaults": {
                    "unit": "ms",
                    "mappings": [],
                    "thresholds": {"mode": "absolute", "steps": [{"color": "green", "value": None}, {"color": "red", "value": 500}]},
                    "custom": {
                        "axisBorderShow": False,
                        "fillOpacity": 12,
                        "drawStyle": "line",
                        "lineInterpolation": "smooth",
                        "extraNote": "y" * 600,
                    },
                },
                "overrides": [],
            },
        }

    raw_dash = json.dumps(
        {
            "dashboard": {
                "uid": "svc-overview",
                "title": "Service Overview",
                "version": 4,
                "schemaVersion": 39,
                "time": {"from": "now-1h", "to": "now"},
                "templating": {"list": [{"name": "service", "type": "query"}]},
                "annotations": {"list": [{"name": "Deploys", "enable": True}]},
                "links": [],
                "panels": [_make_panel(1, 0, 8), _make_panel(2, 8, 10), _make_panel(5, 18, 6)],
            },
            "meta": {"version": 4},
        },
        separators=(",", ":"),
    )
    assert len(raw_dash) > 8000 or len(raw_dash) > 2000
    comp = compact_dashboard_tool_content(raw_dash, max_chars=2000)
    assert len(comp) < len(raw_dash) * 0.65
    pd = json.loads(comp)
    assert pd["_compacted"] is True
    assert pd["_existing_panel_count"] == 3
    assert pd["_next_grid_y"] == 24
    assert pd["_next_panel_id"] == 6
    assert "get_dashboard_by_uid" in pd["_dashboard_edit_note"]
    d = pd["dashboard"]
    assert d["uid"] == "svc-overview"
    assert d["version"] == 4
    assert d["schemaVersion"] == 39
    assert d["time"] == {"from": "now-1h", "to": "now"}
    assert d["templating"]["list"][0]["name"] == "service"
    assert d["annotations"]["list"][0]["name"] == "Deploys"
    assert len(d["panels"]) == 3
    for p in d["panels"]:
        assert p["targets"][0]["expr"].startswith("rate(")
        assert p["fieldConfig"]["defaults"]["unit"] == "ms"
        assert p["fieldConfig"]["defaults"]["thresholds"]["steps"][1]["value"] == 500
        assert "overrides" not in p
        assert "links" not in p
        assert "tooltip" not in p.get("options", {})
    # Strict idempotency.
    assert compact_dashboard_tool_content(comp, max_chars=2000) == comp
    # Small dashboard untouched.
    small = json.dumps({"dashboard": {"uid": "small", "panels": [_make_panel(1, 0, 4)]}})
    assert compact_dashboard_tool_content(small, max_chars=50000) == small


def test_all_compactors_preserve_kv_prefix_across_turns() -> None:
    rag = HybridRAGRetriever()
    full_hex_tid = "abcdef0123456789abcdef0123456789"
    base_msgs = [
        {"role": "system", "content": "You are an SRE."},
        {"role": "user", "content": "Investigate latency and logs for worker"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "query_loki_logs", "arguments": "{}"}}],
        },
        {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "query_loki_logs",
            "content": json.dumps(
                {
                    "data": [{"timestamp": f"1700000{i:03d}", "line": f"level=error msg=timeout #{i}", "labels": {"service": "worker"}} for i in range(60)],
                    "metadata": {"linesReturned": 60, "resultsTruncated": True},
                }
            ),
        },
    ]
    t1_comp = _compact_tool_messages(
        base_msgs, compact_loki=True, compact_tempo=True, compact_dashboard=True
    )
    t1_out, _, _ = inject_rag_context(t1_comp, rag)

    turn2_msgs = base_msgs + [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "get_tempo_trace", "arguments": "{}"}}],
        },
        {
            "role": "tool",
            "tool_call_id": "c2",
            "name": "get_tempo_trace",
            "content": json.dumps(
                {
                    "trace": {
                        "traceId": full_hex_tid,
                        "services": [
                            {
                                "serviceName": "worker",
                                "scopes": [{"name": "s", "spans": [{"spanId": "1", "name": "op", "startTimeUnixNano": "1000000", "endTimeUnixNano": "9000000", "status": {"code": "OK"}}]}],
                            }
                        ],
                    }
                }
            ),
        },
    ]
    t2_comp = _compact_tool_messages(
        turn2_msgs, compact_loki=True, compact_tempo=True, compact_dashboard=True
    )
    t2_out, _, _ = inject_rag_context(t2_comp, rag)

    # Every prior message messages[0..len(t1_out)-1] MUST be byte-for-byte identical.
    assert t2_out[: len(t1_out)] == t1_out
    assert json.loads(t2_out[-1]["content"])["_trace_summary"]["root_span"]["duration_ms"] == 8.0


def test_compact_tempo_metrics_tool_content_native_math_and_idempotency() -> None:
    base_ms = 1700000000000
    samples = [{"timestampMs": str(base_ms + i * 60000), "value": 0} for i in range(290)]
    samples[5] = {"timestampMs": str(base_ms + 5 * 60000), "value": 12}
    samples[10] = {"timestampMs": str(base_ms + 10 * 60000)}  # proto3 omitted zero value
    samples[140] = {"timestampMs": str(base_ms + 140 * 60000), "value": 98.5}
    samples[289] = {"timestampMs": str(base_ms + 289 * 60000), "value": 4}
    exemplars = [
        {"timestampMs": str(base_ms + i * 60000), "value": 98.5 if i == 10 else i, "labels": [{"key": "traceID", "value": {"stringValue": f"tid-{i}"}}]}
        for i in range(25)
    ]

    raw = json.dumps(
        {
            "series": [
                {"labels": [{"key": "service", "value": {"stringValue": "edge"}}], "samples": samples, "exemplars": exemplars},
                {"labels": [{"key": "service", "value": {"stringValue": "api"}}], "samples": samples[:10]},
            ],
            "metrics": {"inspectedBytes": "12345", "totalBlocks": 2},
            "step": "60s",
        },
        separators=(",", ":"),
    )
    comp = compact_tempo_metrics_tool_content(raw, max_points=20, max_sample=12)
    assert len(comp) <= len(raw) * 0.25  # >=75% reduction
    parsed = json.loads(comp)
    # Exact native JSON envelope preserved (NOT wrapped in _trace_summary).
    assert "_trace_summary" not in parsed
    assert parsed["step"] == "60s"
    assert parsed["metrics"]["totalBlocks"] == 2
    s0 = parsed["series"][0]
    assert s0["labels"][0]["key"] == "service"
    assert "samples" not in s0
    assert s0["n"] == 290
    assert s0["start"] == samples[0]["timestampMs"]
    assert s0["end"] == samples[-1]["timestampMs"]
    assert s0["last"] == 4.0
    assert s0["min"] == 0.0
    assert s0["max"] == 98.5
    assert s0["max_ts"] == samples[140]["timestampMs"]
    assert s0["nonzero_n"] == 3
    assert s0["exemplars_n"] == 25
    assert len(s0["exemplars"]) == 8
    assert any(e["value"] == 98.5 for e in s0["exemplars"])
    assert len(s0["sample"]) <= 12
    sample_ts = [p["timestampMs"] for p in s0["sample"]]
    assert samples[0]["timestampMs"] in sample_ts
    assert samples[140]["timestampMs"] in sample_ts
    assert samples[289]["timestampMs"] in sample_ts
    # Short series untouched verbatim.
    assert parsed["series"][1]["samples"] == samples[:10]
    # Strict idempotency.
    assert compact_tempo_metrics_tool_content(comp, max_points=20, max_sample=12) == comp


def test_cap_tool_content_idempotent_and_noop_below_limit() -> None:
    short = "a" * 48000
    assert cap_tool_content(short, max_tool_chars=48000) == short

    big = "H" * 36000 + "M" * 40000 + "T" * 8000
    capped = cap_tool_content(big, max_tool_chars=48000)
    assert len(capped) <= 48000
    assert capped.startswith("H" * 36000)
    assert capped.endswith("T" * 8000)
    assert "[truncated 40000 chars to stay within 64k context window]" in capped
    # Strict idempotency.
    assert cap_tool_content(capped, max_tool_chars=48000) == capped


@pytest.mark.asyncio
async def test_proxy_temperature_override_and_health(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEUTRINO_TEMPERATURE_OVERRIDE", "0.1")
    monkeypatch.setenv("NEUTRINO_COMPACT_TEMPO_METRICS", "1")
    monkeypatch.setenv("NEUTRINO_MAX_TOOL_CHARS", "48000")
    cfg = ProxyConfig.from_env()
    assert cfg.temperature_override == 0.1
    assert cfg.compact_tempo_metrics is True
    assert cfg.max_tool_chars == 48000

    seen_temps: list = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_temps.append(body.get("temperature"))
        return httpx.Response(
            200,
            json={
                "id": "c-temp",
                "model": "neutrino-2",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
            },
        )

    app = create_app(cfg, transport=httpx.MockTransport(handler))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        h = await client.get("/health")
        assert h.status_code == 200
        assert h.json()["temperature_override"] == 0.1
        assert h.json()["compact_tempo_metrics"] is True
        assert h.json()["max_tool_chars"] == 48000

        r = await client.post(
            "/v1/chat/completions",
            json={"model": "neutrino-2", "temperature": 0.7, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 200
    assert seen_temps == [0.1]


# ---------------------------------------------------------------------------
# Phase 1 Guardrails tests
# ---------------------------------------------------------------------------


def _make_dash_read_messages(uid: str = "metrics-board", panels: list[dict] | None = None) -> list[dict]:
    if panels is None:
        panels = [
            {
                "id": 1,
                "title": "Req Rate",
                "type": "timeseries",
                "gridPos": {"x": 0, "y": 0, "w": 12, "h": 8},
                "datasource": {"type": "prometheus", "uid": "prom-main"},
                "targets": [{"refId": "A", "expr": "sum(rate(widget_requests_total[5m]))"}],
            },
            {
                "id": 2,
                "title": "Legacy Peak",
                "type": "stat",
                "gridPos": {"x": 12, "y": 0, "w": 12, "h": 8},
                "datasource": {"type": "prometheus", "uid": "prom-main"},
                "targets": [{"refId": "A", "expr": "max(legacy_gauge_metric)"}],
            },
        ]
    return [
        {"role": "system", "content": "You are an observability assistant."},
        {"role": "user", "content": f"Update dashboard {uid} to add queue panels."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_read",
                    "type": "function",
                    "function": {"name": "get_dashboard_by_uid", "arguments": json.dumps({"uid": uid})},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_read",
            "name": "get_dashboard_by_uid",
            "content": json.dumps({"dashboard": {"uid": uid, "panels": panels}, "meta": {"version": 1}}),
        },
    ]


def test_dashboard_guard_dropped_panel_and_nested_row_preservation() -> None:
    from neutrino_o11y.gateway.guardrails import check_dashboard_write

    nested_panels = [
        {
            "id": 1,
            "title": "Top Panel",
            "type": "timeseries",
            "gridPos": {"x": 0, "y": 0, "w": 24, "h": 8},
            "targets": [{"refId": "A", "expr": "rate(alpha_req_total[5m])"}],
        },
        {
            "id": 10,
            "title": "Details Row",
            "type": "row",
            "collapsed": True,
            "gridPos": {"x": 0, "y": 8, "w": 24, "h": 1},
            "panels": [
                {
                    "id": 11,
                    "title": "Nested Child",
                    "type": "timeseries",
                    "gridPos": {"x": 0, "y": 9, "w": 12, "h": 8},
                    "targets": [{"refId": "A", "expr": "alpha_child_gauge"}],
                }
            ],
        },
    ]
    msgs = _make_dash_read_messages("board-a", nested_panels)

    # Full dashboard JSON string dropping id=1 and nested id=11.
    bad_args = {
        "uid": "board-a",
        "dashboard": json.dumps({"uid": "board-a", "panels": [{"id": 10, "title": "Details Row", "type": "row", "gridPos": {"x": 0, "y": 0, "w": 24, "h": 1}, "panels": []}]}),
    }
    issues = check_dashboard_write(msgs, "update_dashboard", bad_args)
    joined = " ".join(issues)
    assert "drops previously existing panel ID(s)" in joined
    assert "1" in joined and "11" in joined
    assert "nested panel ID(s)" in joined

    # Preserving top-level, row, and nested panel passes cleanly.
    good_dash = {"uid": "board-a", "panels": nested_panels}
    assert check_dashboard_write(msgs, "update_dashboard", {"uid": "board-a", "dashboard": good_dash}) == []


def test_dashboard_guard_gridpos_geometry_and_untouched_legacy_panel() -> None:
    from neutrino_o11y.gateway.guardrails import check_dashboard_write

    msgs = _make_dash_read_messages("board-b")
    existing = json.loads(msgs[-1]["content"])["dashboard"]["panels"]

    # Adding valid non-overlapping touching panel must NOT false-positive on untouched legacy id=2.
    valid_new = {
        "id": 3,
        "title": "Queue Peak",
        "type": "stat",
        "gridPos": {"x": 0, "y": 8, "w": 12, "h": 6},
        "datasource": {"type": "prometheus", "uid": "prom-main"},
        "targets": [{"refId": "A", "expr": "max_over_time(alpha_queue_depth{svc=\"alpha\"}[$__range])"}],
    }
    assert check_dashboard_write(msgs, "update_dashboard", {"uid": "board-b", "dashboard": {"uid": "board-b", "panels": existing + [valid_new]}}) == []

    # Overlapping + x+w>24 + negative/non-positive dimensions.
    bad_panels = [
        {"id": 3, "title": "Overlap", "type": "timeseries", "gridPos": {"x": 2, "y": 2, "w": 12, "h": 6}, "targets": []},
        {"id": 4, "title": "Wide", "type": "timeseries", "gridPos": {"x": 16, "y": 8, "w": 12, "h": 6}, "targets": []},
        {"id": 5, "title": "BadDims", "type": "timeseries", "gridPos": {"x": -1, "y": -2, "w": 0, "h": -3}, "targets": []},
    ]
    issues = check_dashboard_write(msgs, "update_dashboard", {"uid": "board-b", "dashboard": {"uid": "board-b", "panels": existing + bad_panels}})
    joined = " ".join(issues)
    assert "Overlapping gridPos" in joined
    assert "x+w=28 > 24" in joined
    assert "x=-1 < 0" in joined
    assert "y=-2 < 0" in joined
    assert "w=0 <= 0" in joined
    assert "h=-3 <= 0" in joined


def test_dashboard_guard_promql_bare_instant_agg_and_operations_schema() -> None:
    from neutrino_o11y.gateway.guardrails import check_dashboard_write

    msgs = _make_dash_read_messages("board-c")
    # mcp-grafana operations format with trailing space in "$.panels/- ".
    bad_ops = {
        "uid": "board-c",
        "operations": [
            {
                "op": "add",
                "path": "$.panels/- ",
                "value": {
                    "id": 3,
                    "title": "Peak Depth",
                    "type": "stat",
                    "gridPos": {"x": 0, "y": 8, "w": 12, "h": 6},
                    "datasource": {"type": "prometheus", "uid": "prom-main"},
                    "targets": [{"refId": "A", "expr": 'max(alpha_queue_depth{svc="alpha"})'}],
                },
            },
            {
                "op": "add",
                "path": "$.panels/- ",
                "value": {
                    "id": 4,
                    "title": "Ratio Share",
                    "type": "timeseries",
                    "gridPos": {"x": 12, "y": 8, "w": 12, "h": 6},
                    "datasource": {"type": "prometheus", "uid": "prom-main"},
                    "targets": [{"refId": "A", "expr": 'max(alpha_queue_depth{svc="beta"}) / max(alpha_queue_depth{svc="alpha"})'}],
                },
            },
        ],
    }
    issues = check_dashboard_write(msgs, "update_dashboard", bad_ops)
    assert len(issues) == 2
    assert all("Bare instant aggregator" in msg for msg in issues)

    # Also catch on patch_dashboard with bare min()/avg() on gauge/bargauge.
    patch_bad = {
        "uid": "board-c",
        "patch": [
            {
                "op": "add",
                "path": "/panels/-",
                "value": {
                    "id": 5,
                    "title": "Avg Gauge",
                    "type": "bargauge",
                    "gridPos": {"x": 0, "y": 14, "w": 12, "h": 6},
                    "targets": [{"refId": "A", "expr": "avg(beta_latency_ms)"}],
                },
            }
        ],
    }
    assert len(check_dashboard_write(msgs, "patch_dashboard", patch_bad)) == 1

    # Valid range aggregations, rate(), HTTP path strings, and Loki panels must NOT false-positive.
    good_ops = {
        "uid": "board-c",
        "operations": [
            {
                "op": "add",
                "path": "$.panels/- ",
                "value": {
                    "id": 3,
                    "title": "Peak Range",
                    "type": "stat",
                    "gridPos": {"x": 0, "y": 8, "w": 8, "h": 6},
                    "targets": [{"refId": "A", "expr": 'max_over_time(alpha_queue_depth{route="/api/v1/items"}[$__range])'}],
                },
            },
            {
                "op": "add",
                "path": "$.panels/- ",
                "value": {
                    "id": 4,
                    "title": "Max Rate",
                    "type": "gauge",
                    "gridPos": {"x": 8, "y": 8, "w": 8, "h": 6},
                    "targets": [{"refId": "A", "expr": "max by (svc) (rate(alpha_req_total[$__range]))"}],
                },
            },
            {
                "op": "add",
                "path": "$.panels/- ",
                "value": {
                    "id": 5,
                    "title": "Path Filter",
                    "type": "timeseries",
                    "gridPos": {"x": 16, "y": 8, "w": 8, "h": 6},
                    "targets": [{"refId": "A", "expr": 'max(alpha_info{route="/api/v1/items"})'}],
                },
            },
            {
                "op": "add",
                "path": "$.panels/- ",
                "value": {
                    "id": 6,
                    "title": "Warn Logs",
                    "type": "logs",
                    "gridPos": {"x": 0, "y": 14, "w": 24, "h": 6},
                    "datasource": {"type": "loki", "uid": "loki-main"},
                    "targets": [{"refId": "A", "expr": '{svc="alpha"} |= "warn"'}],
                },
            },
        ],
    }
    assert check_dashboard_write(msgs, "update_dashboard", good_ops) == []


def test_loki_truncation_detection_rules() -> None:
    from neutrino_o11y.gateway.guardrails import check_loki_truncation

    def _loki_msgs(logql: str, payload: dict, limit: int = 10) -> list[dict]:
        return [
            {"role": "user", "content": "How many warnings occurred?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "lk1",
                        "type": "function",
                        "function": {"name": "query_loki_logs", "arguments": json.dumps({"logql": logql, "limit": limit})},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "lk1", "name": "query_loki_logs", "content": json.dumps(payload)},
        ]

    # Triggers on metadata.resultsTruncated=true + numeric answer.
    trunc_msgs = _loki_msgs(
        '{svc="alpha"} |= "warn"',
        {"data": [{"line": "warn msg"}], "metadata": {"linesReturned": 10, "maxLinesAllowed": 10, "resultsTruncated": True}},
        limit=10,
    )
    assert check_loki_truncation(trunc_msgs, "There were 10 warnings in total, peak lag 520s.") is not None

    # Qualitative answer with version/timestamp/window does NOT trigger.
    assert check_loki_truncation(trunc_msgs, "Warnings are isolated to alpha-svc after the v2.5.0 rollout around 2026-12-28T14:30:00Z in the last 12h.") is None

    # Explicit resultsTruncated=false does NOT trigger.
    ok_msgs = _loki_msgs(
        '{svc="alpha"} |= "warn"',
        {"data": [{"line": "warn msg"}], "metadata": {"linesReturned": 1, "maxLinesAllowed": 10, "resultsTruncated": False}},
        limit=10,
    )
    assert check_loki_truncation(ok_msgs, "There was 1 warning recorded.") is None

    # Compacted truncation marker triggers.
    comp_msgs = _loki_msgs(
        '{svc="alpha"}',
        {"_compacted": True, "returned_lines": 50, "results_truncated": True, "_compaction_note": "Raw log sample"},
        limit=50,
    )
    assert check_loki_truncation(comp_msgs, "Peak latency was 940ms across 50 entries.") is not None

    # Lines returned >= limit without explicit resultsTruncated triggers.
    lim_msgs = _loki_msgs(
        '{svc="alpha"}',
        {"data": [{"line": f"l{i}"} for i in range(10)]},
        limit=10,
    )
    assert check_loki_truncation(lim_msgs, "Found 10 matching log lines.") is not None

    # Once a syntactically valid LogQL metric aggregation query ran, must NOT trigger.
    with_metric = trunc_msgs + [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "lk2",
                    "type": "function",
                    "function": {"name": "query_loki_logs", "arguments": json.dumps({"logql": 'sum(count_over_time({svc="alpha"} |= "warn" [6h]))'})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "lk2", "name": "query_loki_logs", "content": '{"data":{"result":[{"value":[1,"42"]}]}}'},
    ]
    assert check_loki_truncation(with_metric, "Total count is 42 warnings.") is None

    # Invalid metric syntax missing `unwrap` and `[range]` must STILL trigger truncation check.
    with_invalid_metric = trunc_msgs + [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "lk_bad",
                    "type": "function",
                    "function": {"name": "query_loki_logs", "arguments": json.dumps({"logql": '{svc="alpha"} | json | lag_seconds | max_over_time(12h)'})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "lk_bad", "name": "query_loki_logs", "content": '{"error":"parse error"}'},
    ]
    assert check_loki_truncation(with_invalid_metric, "Peak lag is 268s.") is not None

    # Valid unwrap + range vector suppresses trigger.
    with_valid_unwrap = trunc_msgs + [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "lk_ok",
                    "type": "function",
                    "function": {"name": "query_loki_logs", "arguments": json.dumps({"logql": 'max_over_time({svc="alpha"} | json | unwrap lag_seconds [12h])'})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "lk_ok", "name": "query_loki_logs", "content": '{"data":{"result":[{"value":[1,"530"]}]}}'},
    ]
    assert check_loki_truncation(with_valid_unwrap, "Peak lag is 530s.") is None

    # Dashboard tasks and non-quantitative prompts must NOT trigger loki_truncation.
    qual_prompt_msgs = [{"role": "user", "content": "Did the v2.5.0 rollout trigger these warnings?"}] + trunc_msgs[1:]
    assert check_loki_truncation(qual_prompt_msgs, "Saw 10 warning lines after rollout.") is None
    dash_msgs = trunc_msgs + [
        {"role": "tool", "tool_call_id": "d1", "name": "get_dashboard_by_uid", "content": '{"dashboard":{"uid":"b","panels":[]}}'}
    ]
    assert check_loki_truncation(dash_msgs, "Added panel showing 10 warning lines.") is None


def test_grounding_check_conversions_exclusions_and_fabrication() -> None:
    from neutrino_o11y.gateway.guardrails import check_grounding

    raw_bytes = bytes.fromhex("00112233445566778899aabbccddeeff")
    b64_tid = base64.b64encode(raw_bytes).decode("ascii")
    hex_tid_b64 = raw_bytes.hex()
    direct_tid = "abcdef0123456789abcdef0123456789"
    fake_tid = "deadbeefcafebabedeadbeefcafebabe"

    msgs = [
        {"role": "user", "content": "Check if we meet our 99.9% SLO over the last 6 hours and inspect slow traces."},
        {
            "role": "tool",
            "tool_call_id": "t1",
            "name": "query_prometheus",
            "content": json.dumps({"data": {"result": [{"value": [1700000000, "0.089286"]}, {"value": [1700000000, "530.4"]}]}}),
        },
        {
            "role": "tool",
            "tool_call_id": "t2",
            "name": "get_tempo_trace",
            "content": json.dumps(
                {
                    "trace": {
                        "traceId": b64_tid,
                        "services": [
                            {
                                "serviceName": "alpha-svc",
                                "scopes": [
                                    {
                                        "spans": [
                                            {
                                                "name": "op",
                                                "startTimeUnixNano": "1000000000",
                                                "endTimeUnixNano": "1342000000",
                                            }
                                        ]
                                    }
                                ],
                            }
                        ],
                    },
                    "related": direct_tid.upper(),
                    "durationNanos": 15004000000,
                }
            ),
        },
    ]

    # Exact + case-insensitive hex + b64-decoded trace ID + ns->ms + ns->s + ratio->pct + pct->ratio + rounding + prompt/structural exclusions.
    grounded_answer = (
        f"1. Trace `{direct_tid}` and `{hex_tid_b64}` took 342ms and 15.0s respectively (peak lag 530 s).\n"
        "2. Error share is 8.9% (ratio 0.089), below the 99.9% SLO over the last 6h.\n"
        "3. Saw HTTP 200, 404, and 500 across 3 panels on port 8080 during v2.5.0 on 2026-12-28T14:30:00Z.\n"
        "4. Query `rate(widget_requests_total[5m])` used p95 over 2026."
    )
    bad_tids, bad_nums = check_grounding(msgs, grounded_answer, check_numbers=True)
    assert bad_tids == []
    assert bad_nums == []

    # Fabricated trace ID, fabricated latency, and "6%" must NOT be falsely grounded by "6 hours" in prompt!
    hallucinated = f"Trace {fake_tid} took 10.2s with 6% error share and 487 failures."
    bad_tids2, bad_nums2 = check_grounding(msgs, hallucinated, check_numbers=True)
    assert bad_tids2 == [fake_tid]
    assert "10.2s" in bad_nums2
    assert "6%" in bad_nums2
    assert "487" in bad_nums2

    # Default trace-ID-only mode (GW17.1) flags fabricated trace IDs with ZERO numeric false positives.
    tids_only, nums_only = check_grounding(msgs, hallucinated)
    assert tids_only == [fake_tid]
    assert nums_only == []


def test_duplicate_loop_breaker_key_order_and_lookback() -> None:
    from neutrino_o11y.gateway.guardrails import canonical_tool_signature, check_duplicate_tool_calls

    assert canonical_tool_signature("query_loki_logs", '{"b":2,"a":1}') == canonical_tool_signature(
        "query_loki_logs", {"a": 1, "b": 2}
    )

    msgs = [
        {"role": "user", "content": "Investigate"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "query_loki_logs", "arguments": '{"a": 1, "b": 2}'}}],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "query_loki_logs", "content": "{}"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "query_prometheus", "arguments": '{"expr": "up"}'}}],
        },
        {"role": "tool", "tool_call_id": "c2", "name": "query_prometheus", "content": "{}"},
    ]
    # Identical to 2 turns ago (ignoring JSON key order).
    assert check_duplicate_tool_calls(
        msgs,
        [{"id": "c3", "type": "function", "function": {"name": "query_loki_logs", "arguments": '{"b":2,"a":1}'}}],
        lookback_turns=2,
    ) == [0]
    # Distinct args allowed.
    assert check_duplicate_tool_calls(
        msgs,
        [{"id": "c3", "type": "function", "function": {"name": "query_loki_logs", "arguments": '{"a": 9, "b": 2}'}}],
        lookback_turns=2,
    ) == []
    # Duplicate inside same turn caught.
    assert check_duplicate_tool_calls(
        msgs,
        [
            {"id": "c3", "type": "function", "function": {"name": "list_datasources", "arguments": "{}"}},
            {"id": "c4", "type": "function", "function": {"name": "list_datasources", "arguments": "{}"}},
        ],
        lookback_turns=2,
    ) == [1]
    # Call older than lookback=2 allowed.
    msgs_older = msgs + [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "list_datasources", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c3", "name": "list_datasources", "content": "[]"},
    ]
    assert check_duplicate_tool_calls(
        msgs_older,
        [{"id": "c4", "type": "function", "function": {"name": "query_loki_logs", "arguments": '{"a":1,"b":2}'}}],
        lookback_turns=2,
    ) == []


@pytest.mark.asyncio
async def test_proxy_guardrails_dashboard_retry_and_kv_prefix_immutability(tmp_path: Path) -> None:
    seen_requests: list[dict] = []
    log_path = tmp_path / "traj.jsonl"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append(body)
        if len(seen_requests) == 1:
            return httpx.Response(
                200,
                json={
                    "id": "r1",
                    "model": "neutrino-2",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "u1",
                                        "type": "function",
                                        "function": {
                                            "name": "update_dashboard",
                                            "arguments": json.dumps(
                                                {
                                                    "uid": "metrics-board",
                                                    "operations": [
                                                        {
                                                            "op": "add",
                                                            "path": "$.panels/- ",
                                                            "value": {
                                                                "id": 3,
                                                                "title": "Peak",
                                                                "type": "stat",
                                                                "gridPos": {"x": 0, "y": 8, "w": 12, "h": 6},
                                                                "targets": [{"refId": "A", "expr": "max(alpha_queue_depth)"}],
                                                            },
                                                        }
                                                    ],
                                                }
                                            ),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "r2",
                "model": "neutrino-2",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "u2",
                                    "type": "function",
                                    "function": {
                                        "name": "update_dashboard",
                                        "arguments": json.dumps(
                                            {
                                                "uid": "metrics-board",
                                                "operations": [
                                                    {
                                                        "op": "add",
                                                        "path": "$.panels/- ",
                                                        "value": {
                                                            "id": 3,
                                                            "title": "Peak",
                                                            "type": "stat",
                                                            "gridPos": {"x": 0, "y": 8, "w": 12, "h": 6},
                                                            "targets": [{"refId": "A", "expr": "max_over_time(alpha_queue_depth[$__range])"}],
                                                        },
                                                    }
                                                ],
                                            }
                                        ),
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"total_tokens": 120},
            },
        )

    cfg = ProxyConfig(guardrails_enabled=True, trajectory_log_path=str(log_path))
    app = create_app(cfg, transport=httpx.MockTransport(handler))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        h = await client.get("/health")
        assert h.json()["guardrails_enabled"] is True
        r = await client.post("/v1/chat/completions", json={"model": "neutrino-2", "messages": _make_dash_read_messages()})

    assert r.status_code == 200
    assert len(seen_requests) == 2
    assert r.headers["X-Neutrino-Guardrails-Triggered"] == "dashboard_write"
    assert r.headers["X-Neutrino-Guardrails-Retries"] == "1"
    # Strict KV-prefix immutability: initial messages prefix MUST match byte-for-byte!
    init_msgs = seen_requests[0]["messages"]
    retry_msgs = seen_requests[1]["messages"]
    assert json.dumps(retry_msgs[: len(init_msgs)], sort_keys=True) == json.dumps(init_msgs, sort_keys=True)
    assert retry_msgs[0] == {"role": "system", "content": "You are an observability assistant."}
    assert retry_msgs[-1]["role"] == "tool"
    assert "blocked_by_guardrail" in retry_msgs[-1]["content"]
    # Final returned call is the fixed query.
    final_args = json.loads(r.json()["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
    assert "max_over_time" in final_args["operations"][0]["value"]["targets"][0]["expr"]

    recs = read_trajectories(log_path)
    assert len(recs) == 1
    assert recs[0].metadata["guardrails_enabled"] is True
    assert recs[0].metadata["guardrails_triggered"] == ["dashboard_write"]
    assert recs[0].metadata["guardrails_retries"] == 1


@pytest.mark.asyncio
async def test_proxy_guardrails_loki_grounding_loop_caps_and_disabled_passthrough() -> None:
    # 1. Loki truncation triggers at most once; retry draft returned cleanly without infinite loop.
    loki_calls: list[dict] = []

    def loki_handler(request: httpx.Request) -> httpx.Response:
        loki_calls.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "id": f"lk-{len(loki_calls)}",
                "model": "neutrino-2",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Total 50 errors occurred."}}],
            },
        )

    loki_msgs = [
        {"role": "system", "content": "SRE"},
        {"role": "user", "content": "Count errors"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "query_loki_logs", "arguments": '{"logql":"{svc=\\"a\\"}","limit":50}'}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "query_loki_logs", "content": json.dumps({"data": [{"line": "err"}], "metadata": {"linesReturned": 50, "resultsTruncated": True}})},
    ]
    app_lk = create_app(
        ProxyConfig(guardrails_enabled=True, guardrail_loki_truncation=True, guardrail_grounding=False),
        transport=httpx.MockTransport(loki_handler),
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app_lk), base_url="http://test") as client:
        r = await client.post("/v1/chat/completions", json={"model": "neutrino-2", "messages": loki_msgs})
    assert r.status_code == 200
    assert len(loki_calls) == 2  # initial + 1 retry max
    assert r.headers["X-Neutrino-Guardrails-Triggered"] == "loki_truncation"
    assert r.headers["X-Neutrino-Guardrails-Retries"] == "1"
    assert loki_calls[1]["messages"][: len(loki_calls[0]["messages"])] == loki_calls[0]["messages"]

    # 2. Grounding triggers at most once.
    gr_calls: list[dict] = []

    def gr_handler(request: httpx.Request) -> httpx.Response:
        gr_calls.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "id": f"gr-{len(gr_calls)}",
                "model": "neutrino-2",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Trace deadbeefcafebabedeadbeefcafebabe took 999ms."}}],
            },
        )

    gr_msgs = [
        {"role": "user", "content": "Find slow trace"},
        {"role": "tool", "tool_call_id": "t1", "name": "search_tempo_traces", "content": '{"traces":[]}'},
    ]
    app_gr = create_app(ProxyConfig(guardrails_enabled=True), transport=httpx.MockTransport(gr_handler))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app_gr), base_url="http://test") as client:
        r = await client.post("/v1/chat/completions", json={"model": "neutrino-2", "messages": gr_msgs})
    assert r.status_code == 200
    assert len(gr_calls) == 2
    assert r.headers["X-Neutrino-Guardrails-Triggered"] == "grounding"
    assert r.headers["X-Neutrino-Guardrails-Retries"] == "1"
    assert "deadbeefcafebabedeadbeefcafebabe" in gr_calls[1]["messages"][-1]["content"]
    assert "do not repeat an identical tool call" in gr_calls[1]["messages"][-1]["content"]
    assert "999ms" not in gr_calls[1]["messages"][-1]["content"]  # GW17.1 default: trace-ID-only grounding

    # 3. Duplicate-call loop breaker respects cap=2 and handles mixed sibling calls.
    dup_calls: list[dict] = []

    def dup_handler(request: httpx.Request) -> httpx.Response:
        dup_calls.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "id": f"dp-{len(dup_calls)}",
                "model": "neutrino-2",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {"id": f"dup_{len(dup_calls)}", "type": "function", "function": {"name": "list_datasources", "arguments": "{}"}},
                                {"id": f"sib_{len(dup_calls)}", "type": "function", "function": {"name": "query_prometheus", "arguments": '{"expr":"up"}'}},
                            ],
                        },
                    }
                ],
            },
        )

    dup_msgs = [
        {"role": "user", "content": "List datasources"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "d0", "type": "function", "function": {"name": "list_datasources", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "d0", "name": "list_datasources", "content": "[]"},
    ]
    app_dp = create_app(ProxyConfig(guardrails_enabled=True, guardrail_max_retries=3), transport=httpx.MockTransport(dup_handler))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app_dp), base_url="http://test") as client:
        r = await client.post("/v1/chat/completions", json={"model": "neutrino-2", "messages": dup_msgs})
    assert r.status_code == 200
    assert len(dup_calls) == 3  # initial + 2 retries (loop_breaker cap=2)
    assert r.headers["X-Neutrino-Guardrails-Triggered"] == "loop_breaker"
    assert r.headers["X-Neutrino-Guardrails-Retries"] == "2"
    # Sibling tool call got a matching deferred tool message.
    tail = dup_calls[1]["messages"][-2:]
    assert tail[0]["tool_call_id"] == "dup_1"
    assert "loop_breaker" in tail[0]["content"]
    assert tail[1]["tool_call_id"] == "sib_1"
    assert "deferred" in tail[1]["content"]

    # 4. Disabled mode is 100% pass-through (zero extra upstream calls).
    off_calls: list[int] = []

    def off_handler(request: httpx.Request) -> httpx.Response:
        off_calls.append(1)
        return httpx.Response(
            200,
            json={
                "id": "off-1",
                "model": "neutrino-2",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Trace deadbeefcafebabedeadbeefcafebabe took 999ms."}}],
            },
        )

    app_off = create_app(ProxyConfig(guardrails_enabled=False), transport=httpx.MockTransport(off_handler))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app_off), base_url="http://test") as client:
        r = await client.post("/v1/chat/completions", json={"model": "neutrino-2", "messages": gr_msgs})
    assert r.status_code == 200
    assert len(off_calls) == 1
    assert r.headers["X-Neutrino-Guardrails-Triggered"] == ""
    assert r.headers["X-Neutrino-Guardrails-Retries"] == "0"


def test_guardrails_env_flags_and_zero_contamination(monkeypatch: pytest.MonkeyPatch) -> None:
    # Defaults match GW17.1: guardrails off overall; when enabled, loki_truncation=False and grounding_numbers=False.
    default_cfg = ProxyConfig()
    assert default_cfg.guardrails_enabled is False
    assert default_cfg.guardrail_dashboard_write is True
    assert default_cfg.guardrail_loop_breaker is True
    assert default_cfg.guardrail_grounding is True
    assert default_cfg.guardrail_grounding_numbers is False
    assert default_cfg.guardrail_loki_truncation is False

    monkeypatch.setenv("NEUTRINO_GUARDRAILS_ENABLED", "true")
    monkeypatch.setenv("NEUTRINO_GUARDRAIL_DASHBOARD_WRITE", "false")
    monkeypatch.setenv("NEUTRINO_GUARDRAIL_LOKI_TRUNCATION", "1")
    monkeypatch.setenv("NEUTRINO_GUARDRAIL_GROUNDING", "1")
    monkeypatch.setenv("NEUTRINO_GUARDRAIL_GROUNDING_NUMBERS", "1")
    monkeypatch.setenv("NEUTRINO_GUARDRAIL_LOOP_BREAKER", "0")
    monkeypatch.setenv("NEUTRINO_GUARDRAIL_MAX_RETRIES", "2")
    cfg = ProxyConfig.from_env()
    assert cfg.guardrails_enabled is True
    assert cfg.guardrail_dashboard_write is False
    assert cfg.guardrail_loki_truncation is True
    assert cfg.guardrail_grounding is True
    assert cfg.guardrail_grounding_numbers is True
    assert cfg.guardrail_loop_breaker is False
    assert cfg.guardrail_max_retries == 2

    gw_dir = Path(__file__).resolve().parent.parent / "src" / "neutrino_o11y" / "gateway"
    combined = "\n".join((gw_dir / fname).read_text(encoding="utf-8") for fname in ("guardrails.py", "proxy.py")).lower()
    for forbidden in (
        "order-service",
        "payment-service",
        "user-service",
        "api-gateway",
        "webapp",
        "auth-cache-refresh",
        "service_cache_refresh_lag",
        "service_retry_queue_depth",
        "user-access-overview",
        "service-overview",
        "svc-annotate",
        "o11y-bench",
        "cache-refresh-lag",
        "find-slow-traces",
        "find-slow-requests",
        "burn-rate-assessment",
        "/users/",
    ):
        assert forbidden not in combined, f"Contamination detected: {forbidden!r}"

