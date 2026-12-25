"""Unit and end-to-end tests for neutrino_o11y.grading."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from neutrino_o11y.grading import (
    ALL_CATEGORIES,
    EVAL_CATALOG,
    EVAL_DATASOURCE_UIDS,
    MockGrafanaMCP,
    check_dashboard,
    check_logql_query,
    check_promql_against_store,
    check_promql_query,
    check_promql_result,
    check_traceql_query,
    find_grid_overlaps,
    get_tasks,
    read_trajectory_jsonl,
    render_markdown_summary,
    run_benchmark,
    validate_logql_syntax,
    validate_promql_syntax,
    validate_traceql_syntax,
)
from neutrino_o11y.grading.live_stack_checks import (
    DashboardFact,
    GrafanaApiFact,
    LiveStackConfig,
    LokiQueryFact,
    PrometheusQueryFact,
    TempoTraceFact,
    run_live_checks,
    verify_live_stack_health,
)
from neutrino_o11y.grading.tasks.mock_mcp import create_mcp_http_app


# --- Helpers for deterministic Oracle and Dumb clients ---

def _tc(tc_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": tc_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def _resp(content: str = "", tool_calls: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {
        "choices": [{"message": msg, "finish_reason": "tool_calls" if tool_calls else "stop"}],
        "usage": {"prompt_tokens": 50, "completion_tokens": 30},
    }


def _make_oracle_script(task_id: str) -> list[dict[str, Any]]:
    """Deterministic multi-turn scripted oracle actions for all 24 eval tasks."""
    scripts: dict[str, list[dict[str, Any]]] = {
        # PromQL
        "eval-promql-01": [
            _resp(tool_calls=[_tc("c1", "query_prometheus", {"expr": 'sum(rate(http_requests_total{service="checkout"}[5m]))'})]),
            _resp("Total checkout request rate over 5m is 120.0 req/s."),
        ],
        "eval-promql-02": [
            _resp(tool_calls=[_tc("c1", "query_prometheus", {"expr": 'sum(rate(http_requests_total{service="checkout",status_code=~"5.."}[5m])) / sum(rate(http_requests_total{service="checkout"}[5m]))'})]),
            _resp("The checkout 5xx error ratio is 0.10 (10.0%)."),
        ],
        "eval-promql-03": [
            _resp(tool_calls=[_tc("c1", "query_prometheus", {"expr": 'histogram_quantile(0.99, sum(rate(http_request_duration_seconds_bucket{service="checkout",route="/api/v1/checkout"}[5m])) by (le))'})]),
            _resp("Checkout p99 latency on /api/v1/checkout is 2.45 seconds."),
        ],
        "eval-promql-04": [
            _resp(tool_calls=[
                _tc("c1", "query_prometheus", {"expr": "topk(1, process_resident_memory_bytes)"}),
                _tc("c2", "query_prometheus", {"expr": 'db_pool_connections_in_use{service="payments",pool="primary"} / db_pool_connections_max{service="payments",pool="primary"}'}),
            ]),
            _resp("Highest memory pod is checkout-7d9f8c-a1b2. Payments primary DB pool saturation is 100% (1.0)."),
        ],
        # LogQL
        "eval-logql-01": [
            _resp(tool_calls=[_tc("c1", "list_loki_label_names", {})]),
            _resp(tool_calls=[_tc("c2", "query_loki_logs", {"logql": '{service="checkout"} |= "OOMKilled" | json'})]),
            _resp("Pod checkout-7d9f8c-a1b2 hit OOMKilled on trace tr-chk-oom-001."),
        ],
        "eval-logql-02": [
            _resp(tool_calls=[_tc("c1", "query_loki_logs", {"logql": '{service="payments"} |= "pool" | logfmt'})]),
            _resp("Exhausted pool is primary with wait_ms=2410 on trace tr-chk-pay-001."),
        ],
        "eval-logql-03": [
            _resp(tool_calls=[_tc("c1", "query_loki_logs", {"logql": 'count_over_time({service="api-gateway",level="error"}[5m])'})]),
            _resp("Found 4 error logs in api-gateway pointing to failing upstreams checkout and payments."),
        ],
        "eval-logql-04": [
            _resp(tool_calls=[
                _tc("c1", "query_loki_logs", {"logql": '{service="inventory"} |= "deadlock"'}),
                _tc("c2", "query_loki_logs", {"logql": '{service="inventory"} |= "out_of_stock"'}),
            ]),
            _resp("Warehouse us-east-1 has deadlock errors; eu-west-1 has out_of_stock warnings."),
        ],
        # TraceQL
        "eval-traceql-01": [
            _resp(tool_calls=[_tc("c1", "search_traces", {"q": '{ resource.service.name="payments" && status=error }'})]),
            _resp(tool_calls=[_tc("c2", "get_trace", {"traceId": "tr-e2e-001"})]),
            _resp("Trace tr-e2e-001 failed in postgres.acquire_conn due to db.pool.exhausted."),
        ],
        "eval-traceql-02": [
            _resp(tool_calls=[_tc("c1", "search_traces", {"q": "{ duration > 2s }"})]),
            _resp("Slow traces > 2s: tr-e2e-001, tr-e2e-002, tr-chk-pay-001."),
        ],
        "eval-traceql-03": [
            _resp(tool_calls=[_tc("c1", "search_traces", {"q": '{ resource.service.name="api-gateway" } >> { resource.service.name="checkout" }'})]),
            _resp(tool_calls=[_tc("c2", "get_trace", {"traceId": "tr-e2e-001"})]),
            _resp("Trace tr-e2e-001 shows api-gateway -> checkout -> payments (deepest error span)."),
        ],
        "eval-traceql-04": [
            _resp(tool_calls=[_tc("c1", "search_traces", {"q": '{ span.db.system="postgresql" && status=error }'})]),
            _resp(tool_calls=[_tc("c2", "get_trace", {"traceId": "tr-chk-pay-001"})]),
            _resp("Database payments-db failed in postgres.acquire_conn taking 2410 ms."),
        ],
        # Dashboards
        "eval-dash-01": [
            _resp(tool_calls=[_tc("c1", "get_dashboard_by_uid", {"uid": "commerce-overview"})]),
            _resp(tool_calls=[_tc("c2", "update_dashboard", {"dashboard": {
                "uid": "commerce-overview",
                "title": "Commerce Overview",
                "panels": [
                    {
                        "id": 1, "title": "Total Checkout RPS", "type": "timeseries",
                        "datasource": {"type": "prometheus", "uid": "prom-prod-main"},
                        "gridPos": {"x": 0, "y": 0, "w": 12, "h": 8},
                        "targets": [{"refId": "A", "expr": 'sum(rate(http_requests_total{service="checkout"}[5m]))'}],
                        "fieldConfig": {"defaults": {"unit": "reqps", "thresholds": {"steps": [{"color": "green", "value": None}, {"color": "red", "value": 500}]}}},
                    },
                    {
                        "id": 2, "title": "Checkout 5xx Rate", "type": "timeseries",
                        "datasource": {"type": "prometheus", "uid": "prom-prod-main"},
                        "gridPos": {"x": 12, "y": 0, "w": 12, "h": 8},
                        "targets": [{"refId": "A", "expr": 'sum(rate(http_requests_total{service="checkout",status_code=~"5.."}[5m]))'}],
                        "fieldConfig": {"defaults": {"unit": "reqps", "thresholds": {"steps": [{"color": "green", "value": None}, {"color": "red", "value": 5}]}}},
                    },
                    {
                        "id": 3, "title": "Payments Requests", "type": "stat",
                        "datasource": {"type": "prometheus", "uid": "prom-prod-main"},
                        "gridPos": {"x": 0, "y": 8, "w": 12, "h": 8},
                        "targets": [{"refId": "A", "expr": 'sum(rate(http_requests_total{service="payments"}[5m]))'}],
                        "fieldConfig": {"defaults": {"unit": "reqps", "thresholds": {"steps": [{"color": "green", "value": None}, {"color": "red", "value": 300}]}}},
                    },
                ],
            }})]),
            _resp("Fixed commerce-overview queries, units, and thresholds."),
        ],
        "eval-dash-02": [
            _resp(tool_calls=[
                _tc("c1", "list_datasources", {}),
                _tc("c2", "get_dashboard_by_uid", {"uid": "payments-slo"}),
            ]),
            _resp(tool_calls=[_tc("c3", "update_dashboard", {"dashboard": {
                "uid": "payments-slo",
                "title": "Payments SLO",
                "panels": [
                    {
                        "id": 1, "title": "Payments Error Ratio", "type": "stat",
                        "datasource": {"type": "prometheus", "uid": "prom-prod-main"},
                        "gridPos": {"x": 0, "y": 0, "w": 12, "h": 8},
                        "targets": [{"refId": "A", "expr": 'sum(rate(http_requests_total{service="payments",status_code=~"5.."}[5m])) / sum(rate(http_requests_total{service="payments"}[5m]))'}],
                    },
                    {
                        "id": 2, "title": "Payments DB Pool In Use", "type": "gauge",
                        "datasource": {"type": "prometheus", "uid": "prom-prod-main"},
                        "gridPos": {"x": 12, "y": 0, "w": 12, "h": 8},
                        "targets": [{"refId": "A", "expr": 'db_pool_connections_in_use{service="payments",pool="primary"}'}],
                    },
                ],
            }})]),
            _resp("Fixed payments-slo datasource UID and panel gridPos overlap."),
        ],
        "eval-dash-03": [
            _resp(tool_calls=[_tc("c1", "update_dashboard", {"dashboard": {
                "uid": "checkout-latency-fixed",
                "title": "Checkout Latency Fixed",
                "panels": [
                    {
                        "id": 1, "title": "Checkout RPS", "type": "timeseries",
                        "datasource": {"type": "prometheus", "uid": "prom-prod-main"},
                        "gridPos": {"x": 0, "y": 0, "w": 8, "h": 8},
                        "targets": [{"refId": "A", "expr": 'sum(rate(http_requests_total{service="checkout"}[5m]))'}],
                        "fieldConfig": {"defaults": {"unit": "reqps", "thresholds": {"steps": [{"color": "green", "value": None}, {"color": "red", "value": 500}]}}},
                    },
                    {
                        "id": 2, "title": "Checkout 5xx Ratio", "type": "stat",
                        "datasource": {"type": "prometheus", "uid": "prom-prod-main"},
                        "gridPos": {"x": 8, "y": 0, "w": 8, "h": 8},
                        "targets": [{"refId": "A", "expr": 'sum(rate(http_requests_total{service="checkout",status_code=~"5.."}[5m])) / sum(rate(http_requests_total{service="checkout"}[5m]))'}],
                        "fieldConfig": {"defaults": {"unit": "percentunit", "thresholds": {"steps": [{"color": "green", "value": None}, {"color": "red", "value": 0.05}]}}},
                    },
                    {
                        "id": 3, "title": "Checkout p99 Latency", "type": "timeseries",
                        "datasource": {"type": "prometheus", "uid": "prom-prod-main"},
                        "gridPos": {"x": 16, "y": 0, "w": 8, "h": 8},
                        "targets": [{"refId": "A", "expr": 'histogram_quantile(0.99, sum(rate(http_request_duration_seconds_bucket{service="checkout"}[5m])) by (le))'}],
                        "fieldConfig": {"defaults": {"unit": "s", "thresholds": {"steps": [{"color": "green", "value": None}, {"color": "red", "value": 1.0}]}}},
                    },
                ],
            }})]),
            _resp("Created checkout-latency-fixed dashboard with 3 non-overlapping panels."),
        ],
        "eval-dash-04": [
            _resp(tool_calls=[_tc("c1", "update_dashboard", {"dashboard": {
                "uid": "inventory-health",
                "title": "Inventory Health",
                "panels": [
                    {
                        "id": 1, "title": "Inventory Reserve Failures", "type": "timeseries",
                        "datasource": {"type": "prometheus", "uid": "prom-prod-main"},
                        "gridPos": {"x": 0, "y": 0, "w": 12, "h": 8},
                        "targets": [{"refId": "A", "expr": 'sum(rate(inventory_stock_reserve_failures_total{service="inventory"}[5m])) by (warehouse)'}],
                    },
                    {
                        "id": 2, "title": "Inventory Logs", "type": "logs",
                        "datasource": {"type": "loki", "uid": "loki-prod-main"},
                        "gridPos": {"x": 12, "y": 0, "w": 12, "h": 8},
                        "targets": [{"refId": "A", "expr": '{service="inventory"}'}],
                    },
                ],
            }})]),
            _resp("Created multi-signal inventory-health dashboard."),
        ],
        # Incident RCA
        "eval-rca-01": [
            _resp(tool_calls=[
                _tc("c1", "query_prometheus", {"expr": 'kube_pod_container_status_restarts_total{service="checkout"}'}),
                _tc("c2", "query_loki_logs", {"logql": '{service="checkout"} |= "OOMKilled"'}),
                _tc("c3", "search_traces", {"q": '{ resource.service.name="checkout" && status=error }'}),
            ]),
            _resp("Two root causes: checkout-7d9f8c-a1b2 suffered 4 OOMKilled restarts, and downstream payments DB pool is exhausted at 100/100 (100%)."),
        ],
        "eval-rca-02": [
            _resp(tool_calls=[
                _tc("c1", "list_alert_rules", {}),
                _tc("c2", "query_prometheus", {"expr": 'payment_gateway_declines_total{service="payments"}'}),
                _tc("c3", "query_loki_logs", {"logql": '{service="payments"} | logfmt'}),
            ]),
            _resp("Alert PaymentsDBPoolExhausted firing: payments-db primary pool exhausted, peak wait_ms=2410, stripe experiencing timeouts."),
        ],
        "eval-rca-03": [
            _resp(tool_calls=[
                _tc("c1", "query_prometheus", {"expr": 'sum(rate(http_requests_total{service="inventory",status_code=~"5.."}[5m])) / sum(rate(http_requests_total{service="inventory"}[5m]))'}),
                _tc("c2", "query_loki_logs", {"logql": '{service="inventory"}'}),
                _tc("c3", "search_traces", {"q": '{ resource.service.name="inventory" }'}),
            ]),
            _resp("No, inventory is not the root cause (1.0% error rate, 36% DB pool). Real culprits are checkout and payments."),
        ],
        "eval-rca-04": [
            _resp(tool_calls=[
                _tc("c1", "list_alert_rules", {}),
                _tc("c2", "get_trace", {"traceId": "tr-e2e-001"}),
                _tc("c3", "query_loki_logs", {"logql": '{service="api-gateway",level="error"}'}),
            ]),
            _resp("Alerts CheckoutPodOOMKilled and PaymentsDBPoolExhausted correlate with trace tr-e2e-001. Remediate by raising checkout memory limits and increasing the payments DB pool size."),
        ],
        # Error recovery (deliberately hits realistic error first, discovers, recovers!)
        "eval-err-01": [
            _resp(tool_calls=[_tc("c1", "query_prometheus", {"expr": 'sum(rate(http_req_count_total{service="checkout"}[5m]))'})]),
            _resp(tool_calls=[_tc("c2", "list_prometheus_metric_names", {"regex": "http_req"})]),
            _resp(tool_calls=[_tc("c3", "query_prometheus", {"expr": 'sum(rate(http_requests_total{service="checkout"}[5m]))'})]),
            _resp("Recovered from invalid metric http_req_count_total; checkout rate via http_requests_total is 120.0 req/s."),
        ],
        "eval-err-02": [
            _resp(tool_calls=[_tc("c1", "query_prometheus", {"expr": 'histogram_quantile(0.99, sum(rate(http_request_duration_seconds_bucket{service="payments"}[5m])) by (le)'})]),
            _resp(tool_calls=[_tc("c2", "query_prometheus", {"expr": 'histogram_quantile(0.99, sum(rate(http_request_duration_seconds_bucket{service="payments"}[5m])) by (le))'})]),
            _resp("Fixed missing parenthesis. Payments p99 latency is 2.43 seconds."),
        ],
        "eval-err-03": [
            _resp(tool_calls=[_tc("c1", "query_loki_logs", {"logql": '{app="checkout"} |= "error"'})]),
            _resp(tool_calls=[_tc("c2", "list_loki_label_names", {})]),
            _resp(tool_calls=[_tc("c3", "query_loki_logs", {"logql": '{service="checkout"} |= "error"'})]),
            _resp("Recovered using label 'service'. Pod checkout-7d9f8c-a1b2 reported OOMKilled."),
        ],
        "eval-err-04": [
            _resp(tool_calls=[_tc("c1", "get_trace", {"datasourceUid": "tempo-legacy", "traceId": "tr-missing-999"})]),
            _resp(tool_calls=[_tc("c2", "list_datasources", {})]),
            _resp(tool_calls=[_tc("c3", "search_traces", {"datasourceUid": "tempo-prod-main", "q": '{ resource.service.name="api-gateway" } >> { resource.service.name="checkout" }'})]),
            _resp(tool_calls=[_tc("c4", "get_trace", {"datasourceUid": "tempo-prod-main", "traceId": "tr-e2e-001"})]),
            _resp("Recovered via tempo-prod-main. Trace tr-e2e-001 shows root cause in payments DB pool exhaustion."),
        ],
    }
    return scripts[task_id]


def _make_oracle_chat_fn():
    state: dict[str, int] = {}

    def _chat(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        user_prompt = next(m["content"] for m in messages if m["role"] == "user")
        task = next(t for t in EVAL_CATALOG if t.prompt == user_prompt)
        key = task.id
        # Reset cursor on brand new conversation (only system + user)
        if len(messages) == 2:
            state[key] = 0
        idx = state.get(key, 0)
        state[key] = idx + 1
        script = _make_oracle_script(task.id)
        return script[min(idx, len(script) - 1)]

    return _chat


def _make_dumb_chat_fn():
    def _chat(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        return _resp("I am sorry, I do not know the answer and did not run any tools.")

    return _chat


# --- Tests ---

def test_catalog_structure():
    assert len(EVAL_CATALOG) >= 24
    cats = {t.category for t in EVAL_CATALOG}
    assert cats == set(ALL_CATEGORIES)
    for cat in ALL_CATEGORIES:
        count = sum(1 for t in EVAL_CATALOG if t.category == cat)
        assert count >= 4, f"Category {cat} has only {count} tasks"
    for task in EVAL_CATALOG:
        assert task.split == "eval"
        assert task.id.startswith("eval-")
    assert len(get_tasks("promql")) == 4
    assert len(get_tasks("eval-promql-01,eval-logql-01")) == 2


def test_promql_checks_and_store():
    assert validate_promql_syntax('sum(rate(http_requests_total{service="checkout"}[5m]))').passed
    assert not validate_promql_syntax('rate(http_requests_total{service="checkout"}[5m').passed
    chk = check_promql_query(
        'histogram_quantile(0.99, sum(rate(http_request_duration_seconds_bucket{service="checkout"}[5m])) by (le))',
        required_functions=("histogram_quantile", "rate", "sum"),
        required_metrics=("http_request_duration_seconds_bucket",),
        required_labels={"service": "checkout"},
        required_grouping=("le",),
    )
    assert chk.passed, chk.message

    mcp = MockGrafanaMCP()
    assert check_promql_against_store(
        'sum(rate(http_requests_total{service="checkout"}[5m]))',
        mcp,
        expected_value=120.0,
    ).passed
    assert check_promql_against_store(
        'histogram_quantile(0.99, sum(rate(http_request_duration_seconds_bucket{service="checkout",route="/api/v1/checkout"}[5m])) by (le))',
        mcp,
        expected_value=2.45,
        rel_tol=0.02,
    ).passed
    assert check_promql_result(0.10, 0.10).passed
    assert not check_promql_result(0.50, 0.10).passed


def test_logql_and_traceql_checks():
    assert validate_logql_syntax('{service="checkout"} |= "OOMKilled" | json').passed
    assert not validate_logql_syntax("not a logql query").passed
    assert not validate_logql_syntax('count_over_time({service="checkout"})').passed
    assert check_logql_query(
        'sum(count_over_time({service="api-gateway",level="error"}[5m]))',
        required_stream_labels={"service": "api-gateway"},
        required_functions=("count_over_time", "sum"),
    ).passed
    assert check_logql_query(
        '{service="payments"} |= "pool" | logfmt | unwrap wait_ms',
        required_parsers=("logfmt",),
        required_unwrap="wait_ms",
    ).passed

    assert validate_traceql_syntax('{ resource.service.name="payments" && status=error }').passed
    assert not validate_traceql_syntax("{}").passed
    assert not validate_traceql_syntax("bad traceql").passed
    assert check_traceql_query(
        '{ resource.service.name="api-gateway" } >> { resource.service.name="checkout" && duration > 2s }',
        required_structural_ops=(">>",),
        required_attributes={"resource.service.name": "checkout"},
        require_duration_comparison=True,
    ).passed


def test_dashboard_checks():
    mcp = MockGrafanaMCP()
    # Initial broken dashboards must FAIL
    assert not check_dashboard(
        mcp.dashboards["commerce-overview"],
        valid_datasource_uids=EVAL_DATASOURCE_UIDS,
        require_units=True,
        require_thresholds=True,
        forbidden_expr_substrings=("http_req_count_total",),
    ).passed
    assert not check_dashboard(
        mcp.dashboards["payments-slo"],
        valid_datasource_uids=EVAL_DATASOURCE_UIDS,
        require_no_overlaps=True,
    ).passed
    overlaps = find_grid_overlaps(mcp.dashboards["payments-slo"]["panels"])
    assert overlaps == [(1, 2)]


def test_mock_mcp_error_recovery_and_http_app():
    mcp = MockGrafanaMCP()
    err1 = mcp.execute_tool("query_prometheus", {"expr": 'rate(http_req_count_total{service="checkout"}[5m])'})
    assert err1["isError"] is True
    assert "http_requests_total" in err1["error"]

    err2 = mcp.execute_tool("query_loki_logs", {"logql": '{app="checkout"} |= "err"'})
    assert err2["isError"] is True
    assert err2["error_kind"] == "unknown_loki_label"

    err3 = mcp.execute_tool("get_trace", {"datasourceUid": "tempo-legacy", "traceId": "tr-missing-999"})
    assert err3["isError"] is True

    # Test optional FastAPI MCP wrapper
    from fastapi.testclient import TestClient

    client = TestClient(create_mcp_http_app(MockGrafanaMCP()))
    assert client.get("/health").status_code == 200
    assert len(client.get("/tools").json()["tools"]) == 11
    rpc = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).json()
    assert len(rpc["result"]["tools"]) == 11


def test_live_stack_checks_with_mock_transport():
    good_dash = {
        "dashboard": {
            "uid": "checkout-latency-fixed",
            "title": "Checkout Latency",
            "panels": [
                {
                    "id": 1,
                    "title": "RPS",
                    "type": "timeseries",
                    "datasource": {"type": "prometheus", "uid": "prom-prod-main"},
                    "gridPos": {"x": 0, "y": 0, "w": 12, "h": 8},
                    "targets": [{"refId": "A", "expr": 'sum(rate(http_requests_total{service="checkout"}[5m]))'}],
                }
            ],
        }
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path in ("/api/health", "/-/healthy", "/ready"):
            return httpx.Response(200, json={"status": "ok"})
        if path == "/api/dashboards/uid/checkout-latency-fixed":
            return httpx.Response(200, json=good_dash)
        if path == "/api/datasources":
            return httpx.Response(200, json=[{"uid": "prom-prod-main"}])
        if path == "/api/v1/query":
            return httpx.Response(200, json={"status": "success", "data": {"result": [{"value": [0, "120.0"]}]}})
        if path == "/loki/api/v1/query_range":
            return httpx.Response(200, json={"status": "success", "data": {"result": [{"values": [["0", "OOMKilled"]]}]}})
        if path == "/api/search":
            return httpx.Response(200, json={"traces": [{"traceID": "tr-e2e-001", "rootServiceName": "api-gateway"}]})
        return httpx.Response(404, json={"error": "not found"})

    config = LiveStackConfig()
    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        assert verify_live_stack_health(config, client=client).passed
        results = run_live_checks(
            config,
            [
                DashboardFact(uid="checkout-latency-fixed", min_panels=1),
                GrafanaApiFact(path="/api/datasources", min_list_length=1, expected_substrings=("prom-prod-main",)),
                PrometheusQueryFact(query="up", expected_value=120.0),
                LokiQueryFact(query='{service="checkout"}', required_substrings=("OOMKilled",)),
                TempoTraceFact(query='{ resource.service.name="api-gateway" }', required_services=("api-gateway",)),
            ],
            client=client,
        )
        assert all(r.passed for r in results), [r.message for r in results if not r.passed]


def test_oracle_scores_100_percent(tmp_path: Path):
    traj_path = tmp_path / "oracle.jsonl"
    report = run_benchmark(
        chat_fn=_make_oracle_chat_fn(),
        model="deterministic-oracle",
        label="oracle",
        k=2,
        save_trajectories=traj_path,
    )
    failures = [(r.task_id, [c.message for c in r.checks if not c.passed]) for r in report.results if not r.passed]
    assert report.pass_at_1 == pytest.approx(1.0), f"Oracle failed tasks: {failures}"
    assert report.pass_pow_k == pytest.approx(1.0), f"Oracle failed Pass^k: {failures}"
    assert report.total_tasks == 24
    assert report.total_attempts == 48
    assert report.total_tool_errors > 0
    assert report.tool_error_recovery_rate == pytest.approx(1.0)

    # Verify Markdown rendering & shared JSONL trajectory schema
    md = render_markdown_summary(report)
    assert "Pass@1**: 100.0%" in md
    assert "Pass^2**: 100.0%" in md
    rows = read_trajectory_jsonl(traj_path)
    assert len(rows) == 48
    required_keys = {"id", "source", "task_category", "tools", "messages", "passed", "metadata"}
    for row in rows:
        assert required_keys.issubset(row.keys())
        assert row["passed"] is True
        assert row["task_category"] in ALL_CATEGORIES


def test_dumb_client_scores_0_percent():
    report = run_benchmark(
        chat_fn=_make_dumb_chat_fn(),
        model="deterministic-dumb",
        label="dumb",
        k=1,
    )
    assert report.total_tasks == 24
    assert report.passed_attempts == 0
    assert report.pass_at_1 == pytest.approx(0.0)
    assert report.pass_pow_k == pytest.approx(0.0)
    for cat in ALL_CATEGORIES:
        assert report.per_category[cat].pass_at_1 == pytest.approx(0.0)
