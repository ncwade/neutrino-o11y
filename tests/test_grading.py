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


# --- o11y_bench_local_judge unit tests ---

def test_o11y_bench_local_judge_numeric_and_count_rules():
    from neutrino_o11y.grading.o11y_bench_local_judge import evaluate_criterion

    share_fact = {"kind": "query", "backend": "prometheus", "query": "ratio"}
    truth = [
        {
            "key": json.dumps(share_fact, sort_keys=True),
            "summary": 'Matching metrics exist in the snapshot window: Query returned 3 results: {job="payment-service"} 0.08658; {job="order-service"} 0.040119; {job="user-service"} 0.018349',
            "error": None,
            "fails": False,
            "debug": {},
        }
    ]
    crit = {"criterion": "The final response states the winning backend's 5xx share accurately.", "weight": 45, "fact": share_fact}

    # Exact ratio or rounded percentage within 1% passes
    assert evaluate_criterion(crit, answer="payment-service had 8.66% 5xx share.", messages=[], truth_entries=truth, example=None)["score"] == 1.0
    assert evaluate_criterion(crit, answer="Share was 0.0866.", messages=[], truth_entries=truth, example=None)["score"] == 1.0
    # Wrong value & 10x slip fail
    assert evaluate_criterion(crit, answer="payment-service had 12.0% 5xx share.", messages=[], truth_entries=truth, example=None)["score"] == 0.0
    assert evaluate_criterion(crit, answer="payment-service had 0.8658% 5xx share.", messages=[], truth_entries=truth, example=None)["score"] == 0.0
    # Empty answer fails as no_answer
    res_empty = evaluate_criterion(crit, answer="", messages=[], truth_entries=truth, example=None)
    assert res_empty["score"] == 0.0
    assert res_empty["outcome"] == "no_answer"

    # Count criterion accepts exact digit or written word, rejects off-by-one
    cnt_fact = {"kind": "query", "backend": "loki", "query": "cnt"}
    cnt_truth = [{"key": json.dumps(cnt_fact, sort_keys=True), "summary": "Query returned 1 result: 3", "error": None, "fails": False, "debug": {}}]
    cnt_crit = {"criterion": "The final response states the count of v2.5.0 deployment log lines accurately.", "weight": 30, "fact": cnt_fact}
    assert evaluate_criterion(cnt_crit, answer="Three services deployed v2.5.0.", messages=[], truth_entries=cnt_truth, example=None)["score"] == 1.0
    assert evaluate_criterion(cnt_crit, answer="There were 3 deployment lines.", messages=[], truth_entries=cnt_truth, example=None)["score"] == 1.0
    assert evaluate_criterion(cnt_crit, answer="There were 4 deployment lines.", messages=[], truth_entries=cnt_truth, example=None)["score"] == 0.0


def test_o11y_bench_local_judge_empty_truth_and_dashboard_diff():
    from neutrino_o11y.grading.o11y_bench_local_judge import evaluate_criterion

    empty_fact = {"kind": "query", "backend": "loki", "query": "empty", "allow_empty": True}
    empty_truth = [{"key": json.dumps(empty_fact, sort_keys=True), "summary": "The query returned no results: nothing matches.", "error": None, "fails": False, "debug": {}}]
    empty_crit = {"criterion": "The final response states that order-service logged no warnings.", "weight": 25, "fact": empty_fact}
    assert evaluate_criterion(empty_crit, answer="No auth-cache-refresh warnings were logged for order-service.", messages=[], truth_entries=empty_truth, example=None)["score"] == 1.0
    assert evaluate_criterion(empty_crit, answer="order-service logged 14 warnings.", messages=[], truth_entries=empty_truth, example=None)["score"] == 0.0

    diff_fact = {"kind": "resource", "resource": "dashboard_diff", "uid": "svc-overview"}
    diff_unchanged = [{
        "key": json.dumps(diff_fact, sort_keys=True),
        "summary": "elements: changed=[] added=[] removed=[]\nlayout: same\nvariables: changed=[] added=[] removed=[]\ndashboard settings unchanged",
        "error": None, "fails": False, "debug": {},
    }]
    diff_edited = [{
        "key": json.dumps(diff_fact, sort_keys=True),
        "summary": 'elements: changed=[panel-2 "Old"] added=[] removed=[]\nlayout: same\nvariables: changed=[] added=[] removed=[]\ndashboard settings changed:\n  annotations: 1 entr(ies) differ',
        "error": None, "fails": False, "debug": {},
    }]
    edit_crit = {"criterion": "The dashboard was edited, and the existing Latency panel was not modified or removed. An unchanged dashboard fails.", "weight": 15, "fact": diff_fact}
    assert evaluate_criterion(edit_crit, answer="Done.", messages=[], truth_entries=diff_unchanged, example=None)["score"] == 0.0
    assert evaluate_criterion(edit_crit, answer="Done.", messages=[], truth_entries=diff_edited, example=None)["score"] == 1.0

    diff_bad = [{
        "key": json.dumps(diff_fact, sort_keys=True),
        "summary": 'elements: changed=[panel-1 "Latency"] added=[] removed=[]\nlayout: same\nvariables: changed=[] added=[] removed=[]\ndashboard settings unchanged',
        "error": None, "fails": False, "debug": {},
    }]
    assert evaluate_criterion(edit_crit, answer="Done.", messages=[], truth_entries=diff_bad, example=None)["score"] == 0.0


def test_o11y_bench_local_judge_cited_trace_and_final_answer_extraction():
    from neutrino_o11y.grading.o11y_bench_local_judge import (
        _Msg,
        evaluate_criterion,
        extract_final_response,
        render_comparison_markdown,
    )

    # Planning turn with tool_calls produces NO final answer
    msgs_planning = [_Msg(role="user", content="Q"), _Msg(role="assistant", content="Let me check", tool_calls=[{"name": "query"}])]
    assert extract_final_response(msgs_planning) == ""

    # Short closing note (<200 chars) prepends nearest earlier >=200 char message
    long_msg = "A" * 220
    msgs_closing = [
        _Msg(role="user", content="Q"),
        _Msg(role="assistant", content=long_msg),
        _Msg(role="assistant", content="Done!"),
    ]
    assert extract_final_response(msgs_closing) == f"{long_msg}\n\nDone!"

    # cited_trace precondition failure returns wrong/0.0
    ct_fact = {"kind": "cited_trace"}
    ct_fail = [{"key": json.dumps({"kind": "cited_trace"}, sort_keys=True), "summary": "No matching trace cited.", "error": None, "fails": True, "debug": {}}]
    ct_crit = {"criterion": "Each span the final response says fails has error status.", "weight": 25, "fact": ct_fact}
    assert evaluate_criterion(ct_crit, answer="Trace abc failed.", messages=[], truth_entries=ct_fail, example=None)["score"] == 0.0

    # Comparison markdown rendering works cleanly
    md = render_comparison_markdown([{
        "label": "demo", "k": 3, "total_tasks": 64, "total_trials": 192,
        "passed_trials": 150, "pass_at_1": 0.7812, "pass_pow_k": 0.7031,
        "pass_pow_k_tasks": 45, "mean_reward": 0.91,
        "deterministic_checks_only_pass_rate": 0.95,
        "per_category": {"prometheus_query": {"pass_pow_k": 0.8, "mean_reward": 0.92}},
    }])
    assert "demo" in md
    assert "70.3%" in md
    assert "prometheus_query" in md


def test_o11y_bench_local_judge_end_to_end_synthetic_job(tmp_path: Path):
    import yaml
    from neutrino_o11y.grading.o11y_bench_local_judge import evaluate_job

    spec_dir = tmp_path / "tasks-spec" / "prometheus_query"
    spec_dir.mkdir(parents=True)
    fact = {"kind": "query", "backend": "prometheus", "query": "up"}
    (spec_dir / "t1.yaml").write_text(yaml.safe_dump({
        "id": "t1",
        "category": "prometheus_query",
        "statement": "What is up?",
        "checks": [{"name": "det_chk", "weight": 20, "type": "state", "params": {"mode": "datasource_inventory"}}],
        "rubric": [{"criterion": "The final response states the value accurately.", "weight": 80, "fact": fact}],
    }))

    job_dir = tmp_path / "job"
    for idx, (ans, chk_score) in enumerate([("Value is 42.", 1.0), ("Value is 99.", 1.0), ("Value is 42.", 0.0)], 1):
        td = job_dir / f"t1__a{idx}"
        (td / "verifier").mkdir(parents=True)
        (td / "agent").mkdir(parents=True)
        (td / "config.json").write_text(json.dumps({"task": {"path": "tasks/t1"}}))
        (td / "verifier" / "grading_details.json").write_text(json.dumps({
            "score": chk_score, "status": "passed" if chk_score == 1.0 else "failed",
            "det_chk": chk_score, "outcome:det_chk": "pass" if chk_score == 1.0 else "wrong",
            "explanation:det_chk": "ok",
        }))
        (td / "verifier" / "truth.json").write_text(json.dumps([{
            "key": json.dumps(fact, sort_keys=True),
            "summary": "Query returned 1 result: 42",
            "error": None, "fails": False, "debug": {},
        }]))
        (td / "agent" / "trajectory.json").write_text(json.dumps({
            "steps": [
                {"source": "user", "message": "What is up?"},
                {"source": "agent", "message": ans},
            ]
        }))

    rep = evaluate_job(job_dir, tmp_path / "tasks-spec", label="synth-k3", calibrate=True)
    assert rep["total_tasks"] == 1
    assert rep["total_trials"] == 3
    assert rep["passed_trials"] == 1
    assert rep["pass_at_1"] == pytest.approx(1 / 3, abs=1e-3)
    assert rep["pass_pow_k"] == 0.0
    assert rep["deterministic_checks_only_pass_rate"] == pytest.approx(2 / 3, abs=1e-3)
    assert "calibration" in rep
