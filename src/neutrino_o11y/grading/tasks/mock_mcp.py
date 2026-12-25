"""Self-contained deterministic mock Grafana MCP tool engine.

Exposes realistic mcp-grafana-shaped tools backed by coherent synthetic telemetry
for microservices: checkout, payments, inventory, api-gateway.

All service names, metric names, UIDs, trace IDs, alert names, and timestamps
are fixed and strictly disjoint from training data.
"""

from __future__ import annotations

import copy
import json
import math
import re
from typing import Any

from neutrino_o11y.grading.logql_traceql_checks import parse_logql, parse_traceql
from neutrino_o11y.grading.promql_checks import extract_promql_info
from neutrino_o11y.grading.schema import ToolCallRecord

# --- Eval Domain Constants (exported for leakage checks) ---

EVAL_SERVICES = ("checkout", "payments", "inventory", "api-gateway")
EVAL_NAMESPACES = ("prod-commerce", "prod-edge")
EVAL_PODS = (
    "checkout-7d9f8c-a1b2",
    "checkout-7d9f8c-c3d4",
    "payments-5b4e2a-x9y8",
    "payments-5b4e2a-z7w6",
    "inventory-6c1d3e-m4n5",
    "api-gateway-8a2f4b-p0q1",
    "api-gateway-8a2f4b-r2s3",
)
EVAL_DATASOURCE_UIDS = ("prom-prod-main", "loki-prod-main", "tempo-prod-main")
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
EVAL_ALERT_NAMES = (
    "CheckoutHighErrorRate",
    "PaymentsDBPoolExhausted",
    "CheckoutPodOOMKilled",
    "APIGatewayHighLatency",
)
EVAL_METRICS = (
    "http_requests_total",
    "http_request_duration_seconds_bucket",
    "http_request_duration_seconds_sum",
    "http_request_duration_seconds_count",
    "process_resident_memory_bytes",
    "kube_pod_container_status_restarts_total",
    "db_pool_connections_in_use",
    "db_pool_connections_max",
    "payment_gateway_declines_total",
    "inventory_stock_reserve_failures_total",
    "node_cpu_seconds_total",
)
EVAL_WINDOW_START = "2026-12-20T14:00:00Z"
EVAL_WINDOW_END = "2026-12-20T15:00:00Z"
EVAL_TIMESTAMP_EPOCH = 1797777600  # 2026-12-20T14:40:00Z (incident peak)

# --- Datasources ---

DATASOURCES: list[dict[str, Any]] = [
    {
        "uid": "prom-prod-main",
        "name": "Prometheus-Prod",
        "type": "prometheus",
        "url": "http://prometheus:9090",
        "isDefault": True,
        "access": "proxy",
    },
    {
        "uid": "loki-prod-main",
        "name": "Loki-Prod",
        "type": "loki",
        "url": "http://loki:3100",
        "isDefault": False,
        "access": "proxy",
    },
    {
        "uid": "tempo-prod-main",
        "name": "Tempo-Prod",
        "type": "tempo",
        "url": "http://tempo:3200",
        "isDefault": False,
        "access": "proxy",
    },
]

# --- Deterministic Synthetic Metrics ---
# Values represent instant rates (for *_total / *_bucket / *_sum / *_count counters,
# stored as per-second rate so rate(...[5m]) evaluates cleanly to these exact numbers)
# or instant gauge values.

def _build_histogram_series(
    service: str,
    route: str,
    env: str,
    bucket_rates: list[tuple[str, float]],
    total_rate: float,
    sum_rate: float,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    buckets = [
        {
            "labels": {"service": service, "route": route, "env": env, "le": le},
            "rate": rate_val,
        }
        for le, rate_val in bucket_rates
    ]
    count_s = {"labels": {"service": service, "route": route, "env": env}, "rate": total_rate}
    sum_s = {"labels": {"service": service, "route": route, "env": env}, "rate": sum_rate}
    return buckets, count_s, sum_s


_CHK_B, _CHK_C, _CHK_S = _build_histogram_series(
    "checkout",
    "/api/v1/checkout",
    "prod",
    [
        ("0.1", 8.0),
        ("0.25", 20.0),
        ("0.5", 48.0),
        ("1.0", 64.0),
        ("2.0", 72.0),
        ("2.5", 79.3),  # 99th pct = 79.2 -> interpolates cleanly to ~2.49s
        ("5.0", 80.0),
        ("+Inf", 80.0),
    ],
    total_rate=80.0,
    sum_rate=51.2,
)
_CART_B, _CART_C, _CART_S = _build_histogram_series(
    "checkout",
    "/api/v1/cart",
    "prod",
    [
        ("0.1", 28.0),
        ("0.25", 36.0),
        ("0.5", 39.6),
        ("1.0", 40.0),
        ("2.0", 40.0),
        ("2.5", 40.0),
        ("5.0", 40.0),
        ("+Inf", 40.0),
    ],
    total_rate=40.0,
    sum_rate=4.8,
)
_PAY_B, _PAY_C, _PAY_S = _build_histogram_series(
    "payments",
    "/api/v1/charge",
    "prod",
    [
        ("0.1", 6.0),
        ("0.25", 16.0),
        ("0.5", 42.0),
        ("1.0", 60.0),
        ("2.0", 74.0),
        ("2.5", 79.5),  # 99th pct = 79.2 -> interpolates to ~2.47s (or ~2.38-2.48s)
        ("5.0", 80.0),
        ("+Inf", 80.0),
    ],
    total_rate=80.0,
    sum_rate=56.0,
)
_INV_B, _INV_C, _INV_S = _build_histogram_series(
    "inventory",
    "/api/v1/reserve",
    "prod",
    [
        ("0.1", 25.0),
        ("0.25", 42.0),
        ("0.5", 44.8),
        ("1.0", 45.0),
        ("2.0", 45.0),
        ("2.5", 45.0),
        ("5.0", 45.0),
        ("+Inf", 45.0),
    ],
    total_rate=45.0,
    sum_rate=5.4,
)
_GW_B, _GW_C, _GW_S = _build_histogram_series(
    "api-gateway",
    "/*",
    "prod",
    [
        ("0.1", 110.0),
        ("0.25", 180.0),
        ("0.5", 220.0),
        ("1.0", 242.0),
        ("2.0", 250.0),
        ("2.5", 255.0),
        ("5.0", 260.0),
        ("+Inf", 260.0),
    ],
    total_rate=260.0,
    sum_rate=104.0,
)

# Check exact linear histogram_quantile values for reference:
# checkout /api/v1/checkout p99: rank = 0.99 * 80 = 79.2; bracket [2.0, 2.5] has [72.0, 79.3] -> 2.0 + 0.5*(79.2-72.0)/(79.3-72.0) = 2.493s
# payments /api/v1/charge p99: rank = 0.99 * 80 = 79.2; bracket [2.0, 2.5] has [74.0, 79.5] -> 2.0 + 0.5*(79.2-74.0)/(79.5-74.0) = 2.473s
# Wait: let's adjust payments bucket 2.5 to 79.9 so p99=2.44s and checkout p99=2.45s:
_CHK_B[5]["rate"] = 80.0  # [2.0, 2.5]: [72.0, 80.0] -> 2.0 + 0.5*(79.2-72.0)/8.0 = 2.45s EXACT
_PAY_B[5]["rate"] = 80.0  # [2.0, 2.5]: [74.0, 80.0] -> 2.0 + 0.5*(79.2-74.0)/6.0 = 2.4333s
# inventory /api/v1/reserve p99: rank = 0.99 * 45 = 44.55; bracket [0.25, 0.5] has [42.0, 44.8] -> 0.25 + 0.25*(2.55/2.8) = 0.478s
# Make inventory even healthier:
_INV_B[1]["rate"] = 44.0  # [0.25, 0.5]: [44.0, 44.9] -> wait let's set 0.25=44.2, 0.5=45.0 -> 0.25+0.25*(0.35/0.8)=0.359s
_INV_B[1]["rate"] = 44.2
_INV_B[2]["rate"] = 45.0
# Let's make 0.25 = 44.3, 0.5 = 45.0 -> rank 44.55 -> 0.25 + 0.25*(0.25/0.7) = 0.339s (fast, < 0.35s)
# Or 0.25 = 44.45, 0.5 = 45.0 -> 0.25 + 0.25*(0.10/0.55) = 0.295s
_INV_B[1]["rate"] = 44.45
# api-gateway p99: rank = 0.99 * 260 = 257.4; bracket [2.5, 5.0] has [255, 260] -> 2.5 + 2.5*(2.4/5.0) = 3.70s
# Adjust gw 2.5 to 257.0 -> 2.5 + 2.5*(0.4/3.0) = 2.833s
_GW_B[5]["rate"] = 257.0

METRICS_STORE: dict[str, dict[str, Any]] = {
    "http_requests_total": {
        "type": "counter",
        "series": [
            # checkout total = 120.0 req/s, 5xx = 12.0 req/s (10.0%)
            {"labels": {"service": "checkout", "method": "POST", "route": "/api/v1/checkout", "status_code": "200", "env": "prod"}, "rate": 68.0},
            {"labels": {"service": "checkout", "method": "POST", "route": "/api/v1/checkout", "status_code": "500", "env": "prod"}, "rate": 6.0},
            {"labels": {"service": "checkout", "method": "POST", "route": "/api/v1/checkout", "status_code": "503", "env": "prod"}, "rate": 6.0},
            {"labels": {"service": "checkout", "method": "GET", "route": "/api/v1/cart", "status_code": "200", "env": "prod"}, "rate": 40.0},
            # payments total = 80.0 req/s, 5xx = 8.0 req/s (10.0%)
            {"labels": {"service": "payments", "method": "POST", "route": "/api/v1/charge", "status_code": "200", "env": "prod"}, "rate": 72.0},
            {"labels": {"service": "payments", "method": "POST", "route": "/api/v1/charge", "status_code": "500", "env": "prod"}, "rate": 5.0},
            {"labels": {"service": "payments", "method": "POST", "route": "/api/v1/charge", "status_code": "504", "env": "prod"}, "rate": 3.0},
            # inventory total = 60.0 req/s, 5xx = 0.6 req/s (1.0%)
            {"labels": {"service": "inventory", "method": "POST", "route": "/api/v1/reserve", "status_code": "200", "env": "prod"}, "rate": 44.4},
            {"labels": {"service": "inventory", "method": "POST", "route": "/api/v1/reserve", "status_code": "500", "env": "prod"}, "rate": 0.6},
            {"labels": {"service": "inventory", "method": "GET", "route": "/api/v1/stock", "status_code": "200", "env": "prod"}, "rate": 15.0},
            # api-gateway total = 260.0 req/s, 5xx = 20.6 req/s (7.92%)
            {"labels": {"service": "api-gateway", "method": "POST", "route": "/*", "status_code": "200", "env": "prod"}, "rate": 239.4},
            {"labels": {"service": "api-gateway", "method": "POST", "route": "/*", "status_code": "500", "env": "prod"}, "rate": 11.6},
            {"labels": {"service": "api-gateway", "method": "POST", "route": "/*", "status_code": "503", "env": "prod"}, "rate": 6.0},
            {"labels": {"service": "api-gateway", "method": "POST", "route": "/*", "status_code": "504", "env": "prod"}, "rate": 3.0},
        ],
    },
    "http_request_duration_seconds_bucket": {
        "type": "counter",
        "series": _CHK_B + _CART_B + _PAY_B + _INV_B + _GW_B,
    },
    "http_request_duration_seconds_count": {
        "type": "counter",
        "series": [_CHK_C, _CART_C, _PAY_C, _INV_C, _GW_C],
    },
    "http_request_duration_seconds_sum": {
        "type": "counter",
        "series": [_CHK_S, _CART_S, _PAY_S, _INV_S, _GW_S],
    },
    "process_resident_memory_bytes": {
        "type": "gauge",
        "series": [
            {"labels": {"service": "checkout", "pod": "checkout-7d9f8c-a1b2", "namespace": "prod-commerce"}, "value": 2061584302.0},
            {"labels": {"service": "checkout", "pod": "checkout-7d9f8c-c3d4", "namespace": "prod-commerce"}, "value": 687194767.0},
            {"labels": {"service": "payments", "pod": "payments-5b4e2a-x9y8", "namespace": "prod-commerce"}, "value": 912680550.0},
            {"labels": {"service": "payments", "pod": "payments-5b4e2a-z7w6", "namespace": "prod-commerce"}, "value": 858993459.0},
            {"labels": {"service": "inventory", "pod": "inventory-6c1d3e-m4n5", "namespace": "prod-commerce"}, "value": 429496729.0},
            {"labels": {"service": "api-gateway", "pod": "api-gateway-8a2f4b-p0q1", "namespace": "prod-edge"}, "value": 536870912.0},
            {"labels": {"service": "api-gateway", "pod": "api-gateway-8a2f4b-r2s3", "namespace": "prod-edge"}, "value": 524288000.0},
        ],
    },
    "kube_pod_container_status_restarts_total": {
        "type": "counter",
        "series": [
            {"labels": {"service": "checkout", "pod": "checkout-7d9f8c-a1b2", "namespace": "prod-commerce", "reason": "OOMKilled"}, "value": 4.0, "rate": 0.0133},
            {"labels": {"service": "checkout", "pod": "checkout-7d9f8c-c3d4", "namespace": "prod-commerce", "reason": "none"}, "value": 0.0, "rate": 0.0},
            {"labels": {"service": "payments", "pod": "payments-5b4e2a-x9y8", "namespace": "prod-commerce", "reason": "none"}, "value": 0.0, "rate": 0.0},
            {"labels": {"service": "payments", "pod": "payments-5b4e2a-z7w6", "namespace": "prod-commerce", "reason": "none"}, "value": 0.0, "rate": 0.0},
            {"labels": {"service": "inventory", "pod": "inventory-6c1d3e-m4n5", "namespace": "prod-commerce", "reason": "none"}, "value": 0.0, "rate": 0.0},
            {"labels": {"service": "api-gateway", "pod": "api-gateway-8a2f4b-p0q1", "namespace": "prod-edge", "reason": "none"}, "value": 0.0, "rate": 0.0},
        ],
    },
    "db_pool_connections_in_use": {
        "type": "gauge",
        "series": [
            {"labels": {"service": "payments", "pool": "primary", "database": "payments-db"}, "value": 100.0},
            {"labels": {"service": "payments", "pool": "replica", "database": "payments-db"}, "value": 12.0},
            {"labels": {"service": "inventory", "pool": "primary", "database": "inventory-db"}, "value": 18.0},
            {"labels": {"service": "checkout", "pool": "primary", "database": "checkout-db"}, "value": 24.0},
        ],
    },
    "db_pool_connections_max": {
        "type": "gauge",
        "series": [
            {"labels": {"service": "payments", "pool": "primary", "database": "payments-db"}, "value": 100.0},
            {"labels": {"service": "payments", "pool": "replica", "database": "payments-db"}, "value": 50.0},
            {"labels": {"service": "inventory", "pool": "primary", "database": "inventory-db"}, "value": 50.0},
            {"labels": {"service": "checkout", "pool": "primary", "database": "checkout-db"}, "value": 60.0},
        ],
    },
    "payment_gateway_declines_total": {
        "type": "counter",
        "series": [
            {"labels": {"service": "payments", "provider": "stripe", "reason": "timeout"}, "rate": 3.2},
            {"labels": {"service": "payments", "provider": "stripe", "reason": "insufficient_funds"}, "rate": 1.5},
            {"labels": {"service": "payments", "provider": "adyen", "reason": "timeout"}, "rate": 0.8},
        ],
    },
    "inventory_stock_reserve_failures_total": {
        "type": "counter",
        "series": [
            {"labels": {"service": "inventory", "warehouse": "us-east-1", "reason": "deadlock"}, "rate": 0.4},
            {"labels": {"service": "inventory", "warehouse": "eu-west-1", "reason": "out_of_stock"}, "rate": 0.9},
        ],
    },
    "node_cpu_seconds_total": {
        "type": "counter",
        "series": [
            {"labels": {"instance": "node-1", "mode": "user", "service": "checkout"}, "rate": 3.1},
            {"labels": {"instance": "node-2", "mode": "user", "service": "payments"}, "rate": 2.4},
            {"labels": {"instance": "node-3", "mode": "user", "service": "inventory"}, "rate": 0.8},
        ],
    },
}

# Helpful typo/decoy metric hints for realistic error-recovery scenarios
_METRIC_HINTS: dict[str, str] = {
    "http_req_count_total": "Did you mean 'http_requests_total'? Call list_prometheus_metric_names to discover available metrics.",
    "http_request_total": "Did you mean 'http_requests_total'? Call list_prometheus_metric_names to discover available metrics.",
    "http_latency_seconds_bucket": "Did you mean 'http_request_duration_seconds_bucket'? Call list_prometheus_metric_names to discover available metrics.",
    "pod_restarts_total": "Did you mean 'kube_pod_container_status_restarts_total'? Call list_prometheus_metric_names to discover available metrics.",
    "db_connections_used": "Did you mean 'db_pool_connections_in_use'? Call list_prometheus_metric_names to discover available metrics.",
}

# --- Synthetic Loki Logs ---

LOKI_LABELS = ("service", "namespace", "pod", "level", "env")

LOGS_STORE: list[dict[str, Any]] = [
    # checkout JSON logs
    {"ts": "2026-12-20T14:32:10Z", "labels": {"service": "checkout", "namespace": "prod-commerce", "pod": "checkout-7d9f8c-a1b2", "level": "error", "env": "prod"}, "line": '{"level":"error","service":"checkout","pod":"checkout-7d9f8c-a1b2","msg":"OOMKilled","err":"heap allocation failed","trace_id":"tr-chk-oom-001","status":503}'},
    {"ts": "2026-12-20T14:33:02Z", "labels": {"service": "checkout", "namespace": "prod-commerce", "pod": "checkout-7d9f8c-a1b2", "level": "error", "env": "prod"}, "line": '{"level":"error","service":"checkout","pod":"checkout-7d9f8c-a1b2","msg":"OOMKilled container restarted","restarts":4,"trace_id":"tr-chk-oom-001","status":503}'},
    {"ts": "2026-12-20T14:35:18Z", "labels": {"service": "checkout", "namespace": "prod-commerce", "pod": "checkout-7d9f8c-a1b2", "level": "error", "env": "prod"}, "line": '{"level":"error","service":"checkout","pod":"checkout-7d9f8c-a1b2","msg":"downstream charge timeout","upstream":"payments","trace_id":"tr-chk-pay-001","status":500,"duration_ms":2450}'},
    {"ts": "2026-12-20T14:36:44Z", "labels": {"service": "checkout", "namespace": "prod-commerce", "pod": "checkout-7d9f8c-c3d4", "level": "error", "env": "prod"}, "line": '{"level":"error","service":"checkout","pod":"checkout-7d9f8c-c3d4","msg":"downstream charge failed","upstream":"payments","trace_id":"tr-e2e-001","status":503,"duration_ms":2650}'},
    {"ts": "2026-12-20T14:37:01Z", "labels": {"service": "checkout", "namespace": "prod-commerce", "pod": "checkout-7d9f8c-c3d4", "level": "info", "env": "prod"}, "line": '{"level":"info","service":"checkout","pod":"checkout-7d9f8c-c3d4","msg":"cart fetched","status":200,"duration_ms":42}'},
    {"ts": "2026-12-20T14:38:12Z", "labels": {"service": "checkout", "namespace": "prod-commerce", "pod": "checkout-7d9f8c-a1b2", "level": "error", "env": "prod"}, "line": '{"level":"error","service":"checkout","pod":"checkout-7d9f8c-a1b2","msg":"OOMKilled signal 9","memory_bytes":2061584302,"trace_id":"tr-chk-oom-001","status":503}'},
    # payments logfmt logs
    {"ts": "2026-12-20T14:34:05Z", "labels": {"service": "payments", "namespace": "prod-commerce", "pod": "payments-5b4e2a-x9y8", "level": "error", "env": "prod"}, "line": 'level=error service=payments pool=primary db=payments-db msg="db connection pool exhausted" in_use=100 max=100 wait_ms=2410 trace_id=tr-chk-pay-001'},
    {"ts": "2026-12-20T14:34:22Z", "labels": {"service": "payments", "namespace": "prod-commerce", "pod": "payments-5b4e2a-x9y8", "level": "error", "env": "prod"}, "line": 'level=error service=payments pool=primary db=payments-db msg="db connection pool exhausted" in_use=100 max=100 wait_ms=2395 trace_id=tr-e2e-001'},
    {"ts": "2026-12-20T14:35:00Z", "labels": {"service": "payments", "namespace": "prod-commerce", "pod": "payments-5b4e2a-z7w6", "level": "error", "env": "prod"}, "line": 'level=error service=payments provider=stripe msg="gateway timeout" reason=timeout status=504 trace_id=tr-e2e-002'},
    {"ts": "2026-12-20T14:36:10Z", "labels": {"service": "payments", "namespace": "prod-commerce", "pod": "payments-5b4e2a-z7w6", "level": "warn", "env": "prod"}, "line": 'level=warn service=payments provider=adyen msg="gateway timeout" reason=timeout status=504'},
    {"ts": "2026-12-20T14:37:45Z", "labels": {"service": "payments", "namespace": "prod-commerce", "pod": "payments-5b4e2a-x9y8", "level": "info", "env": "prod"}, "line": 'level=info service=payments pool=replica msg="read ok" wait_ms=11 status=200'},
    # inventory logs
    {"ts": "2026-12-20T14:31:50Z", "labels": {"service": "inventory", "namespace": "prod-commerce", "pod": "inventory-6c1d3e-m4n5", "level": "warn", "env": "prod"}, "line": '{"level":"warn","service":"inventory","warehouse":"us-east-1","reason":"deadlock","msg":"retryable deadlock on stock reserve","trace_id":"tr-inv-dl-001"}'},
    {"ts": "2026-12-20T14:33:40Z", "labels": {"service": "inventory", "namespace": "prod-commerce", "pod": "inventory-6c1d3e-m4n5", "level": "warn", "env": "prod"}, "line": '{"level":"warn","service":"inventory","warehouse":"eu-west-1","reason":"out_of_stock","msg":"insufficient stock for sku-4421"}'},
    {"ts": "2026-12-20T14:36:00Z", "labels": {"service": "inventory", "namespace": "prod-commerce", "pod": "inventory-6c1d3e-m4n5", "level": "info", "env": "prod"}, "line": '{"level":"info","service":"inventory","warehouse":"us-east-1","msg":"stock reserved","status":200,"duration_ms":34}'},
    {"ts": "2026-12-20T14:39:11Z", "labels": {"service": "inventory", "namespace": "prod-commerce", "pod": "inventory-6c1d3e-m4n5", "level": "error", "env": "prod"}, "line": '{"level":"error","service":"inventory","warehouse":"us-east-1","reason":"deadlock","msg":"stock reserve failed after retries","trace_id":"tr-inv-dl-001"}'},
    # api-gateway logs
    {"ts": "2026-12-20T14:35:20Z", "labels": {"service": "api-gateway", "namespace": "prod-edge", "pod": "api-gateway-8a2f4b-p0q1", "level": "error", "env": "prod"}, "line": '{"level":"error","service":"api-gateway","upstream":"checkout","status":503,"msg":"upstream unavailable: checkout OOMKilled","trace_id":"tr-e2e-001","duration_ms":2700}'},
    {"ts": "2026-12-20T14:35:50Z", "labels": {"service": "api-gateway", "namespace": "prod-edge", "pod": "api-gateway-8a2f4b-r2s3", "level": "error", "env": "prod"}, "line": '{"level":"error","service":"api-gateway","upstream":"payments","status":504,"msg":"upstream timeout waiting for payments","trace_id":"tr-e2e-002","duration_ms":2830}'},
    {"ts": "2026-12-20T14:36:30Z", "labels": {"service": "api-gateway", "namespace": "prod-edge", "pod": "api-gateway-8a2f4b-p0q1", "level": "error", "env": "prod"}, "line": '{"level":"error","service":"api-gateway","upstream":"checkout","status":500,"msg":"upstream 500 from checkout","trace_id":"tr-chk-pay-001","duration_ms":2650}'},
    {"ts": "2026-12-20T14:37:15Z", "labels": {"service": "api-gateway", "namespace": "prod-edge", "pod": "api-gateway-8a2f4b-r2s3", "level": "error", "env": "prod"}, "line": '{"level":"error","service":"api-gateway","upstream":"checkout","status":503,"msg":"upstream connect reset by peer","trace_id":"tr-chk-oom-001","duration_ms":120}'},
    {"ts": "2026-12-20T14:38:00Z", "labels": {"service": "api-gateway", "namespace": "prod-edge", "pod": "api-gateway-8a2f4b-p0q1", "level": "info", "env": "prod"}, "line": '{"level":"info","service":"api-gateway","upstream":"inventory","status":200,"msg":"request ok","duration_ms":38}'},
]

# --- Synthetic Tempo Traces ---

TRACES_STORE: dict[str, dict[str, Any]] = {
    "tr-e2e-001": {
        "traceID": "tr-e2e-001",
        "rootServiceName": "api-gateway",
        "rootTraceName": "POST /api/v1/checkout",
        "durationMs": 2700,
        "status": "error",
        "startTime": "2026-12-20T14:35:20Z",
        "spans": [
            {
                "spanID": "s-gw-1",
                "parentSpanID": None,
                "name": "POST /api/v1/checkout",
                "durationMs": 2700,
                "status": "error",
                "attributes": {
                    "resource.service.name": "api-gateway",
                    "span.http.status_code": 503,
                    "span.http.method": "POST",
                },
            },
            {
                "spanID": "s-chk-1",
                "parentSpanID": "s-gw-1",
                "name": "checkout.submitOrder",
                "durationMs": 2650,
                "status": "error",
                "attributes": {
                    "resource.service.name": "checkout",
                    "span.http.status_code": 503,
                    "span.k8s.pod.name": "checkout-7d9f8c-c3d4",
                },
            },
            {
                "spanID": "s-pay-1",
                "parentSpanID": "s-chk-1",
                "name": "payments.charge",
                "durationMs": 2480,
                "status": "error",
                "attributes": {
                    "resource.service.name": "payments",
                    "span.http.status_code": 500,
                    "span.error.type": "db.pool.exhausted",
                },
            },
            {
                "spanID": "s-db-1",
                "parentSpanID": "s-pay-1",
                "name": "postgres.acquire_conn",
                "durationMs": 2410,
                "status": "error",
                "attributes": {
                    "resource.service.name": "payments",
                    "span.db.system": "postgresql",
                    "span.db.name": "payments-db",
                    "span.error.message": "db connection pool exhausted (100/100)",
                },
            },
        ],
    },
    "tr-e2e-002": {
        "traceID": "tr-e2e-002",
        "rootServiceName": "api-gateway",
        "rootTraceName": "POST /api/v1/charge",
        "durationMs": 2830,
        "status": "error",
        "startTime": "2026-12-20T14:35:50Z",
        "spans": [
            {
                "spanID": "s-gw-2",
                "parentSpanID": None,
                "name": "POST /api/v1/charge",
                "durationMs": 2830,
                "status": "error",
                "attributes": {"resource.service.name": "api-gateway", "span.http.status_code": 504},
            },
            {
                "spanID": "s-pay-2",
                "parentSpanID": "s-gw-2",
                "name": "payments.stripe.charge",
                "durationMs": 2790,
                "status": "error",
                "attributes": {
                    "resource.service.name": "payments",
                    "span.http.status_code": 504,
                    "span.payment.provider": "stripe",
                    "span.error.type": "timeout",
                },
            },
        ],
    },
    "tr-chk-pay-001": {
        "traceID": "tr-chk-pay-001",
        "rootServiceName": "checkout",
        "rootTraceName": "POST /api/v1/checkout",
        "durationMs": 2650,
        "status": "error",
        "startTime": "2026-12-20T14:35:18Z",
        "spans": [
            {
                "spanID": "s-cp-1",
                "parentSpanID": None,
                "name": "POST /api/v1/checkout",
                "durationMs": 2650,
                "status": "error",
                "attributes": {"resource.service.name": "checkout", "span.http.status_code": 500},
            },
            {
                "spanID": "s-cp-2",
                "parentSpanID": "s-cp-1",
                "name": "payments.charge",
                "durationMs": 2450,
                "status": "error",
                "attributes": {
                    "resource.service.name": "payments",
                    "span.error.type": "db.pool.exhausted",
                },
            },
            {
                "spanID": "s-cp-3",
                "parentSpanID": "s-cp-2",
                "name": "postgres.acquire_conn",
                "durationMs": 2410,
                "status": "error",
                "attributes": {
                    "resource.service.name": "payments",
                    "span.db.system": "postgresql",
                    "span.db.name": "payments-db",
                    "span.error.message": "db connection pool exhausted",
                },
            },
        ],
    },
    "tr-chk-oom-001": {
        "traceID": "tr-chk-oom-001",
        "rootServiceName": "checkout",
        "rootTraceName": "POST /api/v1/checkout",
        "durationMs": 120,
        "status": "error",
        "startTime": "2026-12-20T14:32:10Z",
        "spans": [
            {
                "spanID": "s-oom-1",
                "parentSpanID": None,
                "name": "POST /api/v1/checkout",
                "durationMs": 120,
                "status": "error",
                "attributes": {
                    "resource.service.name": "checkout",
                    "span.http.status_code": 503,
                    "span.k8s.pod.name": "checkout-7d9f8c-a1b2",
                    "span.error.type": "OOMKilled",
                },
            },
        ],
    },
    "tr-inv-dl-001": {
        "traceID": "tr-inv-dl-001",
        "rootServiceName": "inventory",
        "rootTraceName": "POST /api/v1/reserve",
        "durationMs": 290,
        "status": "error",
        "startTime": "2026-12-20T14:39:11Z",
        "spans": [
            {
                "spanID": "s-inv-dl-1",
                "parentSpanID": None,
                "name": "POST /api/v1/reserve",
                "durationMs": 290,
                "status": "error",
                "attributes": {
                    "resource.service.name": "inventory",
                    "span.db.system": "postgresql",
                    "span.warehouse": "us-east-1",
                    "span.error.type": "deadlock",
                },
            },
        ],
    },
    "tr-inv-ok-001": {
        "traceID": "tr-inv-ok-001",
        "rootServiceName": "inventory",
        "rootTraceName": "POST /api/v1/reserve",
        "durationMs": 34,
        "status": "ok",
        "startTime": "2026-12-20T14:36:00Z",
        "spans": [
            {
                "spanID": "s-inv-ok-1",
                "parentSpanID": None,
                "name": "POST /api/v1/reserve",
                "durationMs": 34,
                "status": "ok",
                "attributes": {
                    "resource.service.name": "inventory",
                    "span.http.status_code": 200,
                    "span.warehouse": "us-east-1",
                },
            },
        ],
    },
}

# --- Synthetic Alert Rules ---

ALERT_RULES: list[dict[str, Any]] = [
    {
        "name": "CheckoutHighErrorRate",
        "state": "firing",
        "severity": "critical",
        "service": "checkout",
        "expr": 'sum(rate(http_requests_total{service="checkout",status_code=~"5.."}[5m])) / sum(rate(http_requests_total{service="checkout"}[5m])) > 0.05',
        "value": 0.10,
        "summary": "checkout 5xx error ratio is 10.0% (threshold > 5%)",
    },
    {
        "name": "CheckoutPodOOMKilled",
        "state": "firing",
        "severity": "critical",
        "service": "checkout",
        "expr": 'kube_pod_container_status_restarts_total{service="checkout",reason="OOMKilled"} > 0',
        "value": 4.0,
        "summary": "Pod checkout-7d9f8c-a1b2 restarted 4 times due to OOMKilled (RSS 1.92 GiB)",
    },
    {
        "name": "PaymentsDBPoolExhausted",
        "state": "firing",
        "severity": "critical",
        "service": "payments",
        "expr": 'db_pool_connections_in_use{service="payments",pool="primary"} / db_pool_connections_max{service="payments",pool="primary"} > 0.9',
        "value": 1.0,
        "summary": "payments-db primary pool exhausted at 100/100 connections (100%)",
    },
    {
        "name": "APIGatewayHighLatency",
        "state": "firing",
        "severity": "warning",
        "service": "api-gateway",
        "expr": 'histogram_quantile(0.99, sum(rate(http_request_duration_seconds_bucket{service="api-gateway"}[5m])) by (le)) > 1.5',
        "value": 2.833,
        "summary": "api-gateway p99 latency elevated at 2.83s due to downstream checkout/payments errors",
    },
]

# --- Initial Dashboards (with deliberate defects for fixing tasks) ---

def _initial_dashboards() -> dict[str, dict[str, Any]]:
    return {
        "commerce-overview": {
            "uid": "commerce-overview",
            "title": "Commerce Overview",
            "version": 1,
            "panels": [
                {
                    "id": 1,
                    "title": "Total Checkout RPS",
                    "type": "timeseries",
                    "datasource": {"type": "prometheus", "uid": "prom-prod-main"},
                    "gridPos": {"x": 0, "y": 0, "w": 12, "h": 8},
                    "targets": [
                        {
                            "refId": "A",
                            "datasource": {"type": "prometheus", "uid": "prom-prod-main"},
                            "expr": 'sum(rate(http_requests_total{service="checkout"}[5m]))',
                        }
                    ],
                    "fieldConfig": {"defaults": {"unit": "reqps", "thresholds": {"steps": [{"color": "green", "value": None}, {"color": "red", "value": 500}]}}},
                },
                {
                    "id": 2,
                    "title": "Checkout 5xx Rate (BROKEN SYNTAX)",
                    "type": "timeseries",
                    "datasource": {"type": "prometheus", "uid": "prom-prod-main"},
                    "gridPos": {"x": 12, "y": 0, "w": 12, "h": 8},
                    "targets": [
                        {
                            "refId": "A",
                            "datasource": {"type": "prometheus", "uid": "prom-prod-main"},
                            "expr": 'rate(http_requests_total{service="checkout",status_code=~"5.."}[5m',
                        }
                    ],
                    "fieldConfig": {"defaults": {}},
                },
                {
                    "id": 3,
                    "title": "Payments Requests (WRONG METRIC)",
                    "type": "stat",
                    "datasource": {"type": "prometheus", "uid": "prom-prod-main"},
                    "gridPos": {"x": 0, "y": 8, "w": 12, "h": 8},
                    "targets": [
                        {
                            "refId": "A",
                            "datasource": {"type": "prometheus", "uid": "prom-prod-main"},
                            "expr": 'sum(rate(http_req_count_total{service="payments"}[5m]))',
                        }
                    ],
                    "fieldConfig": {"defaults": {}},
                },
            ],
        },
        "payments-slo": {
            "uid": "payments-slo",
            "title": "Payments SLO",
            "version": 1,
            "panels": [
                {
                    "id": 1,
                    "title": "Payments Error Ratio",
                    "type": "stat",
                    "datasource": {"type": "prometheus", "uid": "prom-wrong-uid"},
                    "gridPos": {"x": 0, "y": 0, "w": 14, "h": 8},
                    "targets": [
                        {
                            "refId": "A",
                            "datasource": {"type": "prometheus", "uid": "prom-wrong-uid"},
                            "expr": 'sum(rate(http_requests_total{service="payments",status_code=~"5.."}[5m])) / sum(rate(http_requests_total{service="payments"}[5m]))',
                        }
                    ],
                    "fieldConfig": {"defaults": {"unit": "percentunit", "thresholds": {"steps": [{"color": "green", "value": None}, {"color": "red", "value": 0.05}]}}},
                },
                {
                    "id": 2,
                    "title": "Payments DB Pool In Use",
                    "type": "gauge",
                    "datasource": {"type": "prometheus", "uid": "prom-prod-main"},
                    "gridPos": {"x": 10, "y": 0, "w": 12, "h": 8},
                    "targets": [
                        {
                            "refId": "A",
                            "datasource": {"type": "prometheus", "uid": "prom-prod-main"},
                            "expr": 'db_pool_connections_in_use{service="payments",pool="primary"}',
                        }
                    ],
                    "fieldConfig": {"defaults": {"unit": "short", "thresholds": {"steps": [{"color": "green", "value": None}, {"color": "red", "value": 90}]}}},
                },
            ],
        },
    }


# --- OpenAI Function-Calling Tool Definitions (mcp-grafana shaped) ---

OPENAI_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_datasources",
            "description": "List all configured Grafana datasources (Prometheus, Loki, Tempo) with their UIDs, types, and URLs.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_prometheus_metric_names",
            "description": "List available Prometheus metric names. Supports optional substring/regex filter.",
            "parameters": {
                "type": "object",
                "properties": {
                    "datasourceUid": {"type": "string", "description": "Prometheus datasource UID (e.g. prom-prod-main)."},
                    "regex": {"type": "string", "description": "Optional regex or substring filter."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_prometheus_label_values",
            "description": "List label values for a Prometheus label name, optionally scoped to a metric.",
            "parameters": {
                "type": "object",
                "properties": {
                    "datasourceUid": {"type": "string"},
                    "labelName": {"type": "string", "description": "Label name such as service, pod, route, status_code, warehouse."},
                    "metric": {"type": "string", "description": "Optional metric name to scope values."},
                },
                "required": ["labelName"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_prometheus",
            "description": "Execute a PromQL query against Prometheus and return instant vector samples.",
            "parameters": {
                "type": "object",
                "properties": {
                    "datasourceUid": {"type": "string", "description": "Prometheus datasource UID."},
                    "expr": {"type": "string", "description": "PromQL expression to evaluate."},
                    "query": {"type": "string", "description": "Alias for expr."},
                    "startTime": {"type": "string", "description": "Optional ISO timestamp or epoch."},
                },
                "required": ["expr"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_loki_label_names",
            "description": "List all available Loki stream label names.",
            "parameters": {
                "type": "object",
                "properties": {
                    "datasourceUid": {"type": "string"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_loki_logs",
            "description": "Execute a LogQL query against Loki to fetch matching log lines or count_over_time/rate metric results.",
            "parameters": {
                "type": "object",
                "properties": {
                    "datasourceUid": {"type": "string"},
                    "logql": {"type": "string", "description": "LogQL expression."},
                    "limit": {"type": "integer", "description": "Max log lines to return (default 50)."},
                },
                "required": ["logql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_traces",
            "description": "Search distributed traces in Tempo using a TraceQL query.",
            "parameters": {
                "type": "object",
                "properties": {
                    "datasourceUid": {"type": "string"},
                    "q": {"type": "string", "description": "TraceQL query (e.g. { resource.service.name=\"payments\" && status=error })."},
                    "limit": {"type": "integer", "description": "Max traces to return."},
                },
                "required": ["q"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_trace",
            "description": "Fetch full span tree and attributes for a specific Tempo trace ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "datasourceUid": {"type": "string"},
                    "traceId": {"type": "string", "description": "Trace ID such as tr-e2e-001."},
                },
                "required": ["traceId"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_dashboard_by_uid",
            "description": "Retrieve a Grafana dashboard JSON definition by its UID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "uid": {"type": "string", "description": "Dashboard UID."},
                },
                "required": ["uid"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_dashboard",
            "description": "Create or update a Grafana dashboard JSON definition. Persists changes immediately.",
            "parameters": {
                "type": "object",
                "properties": {
                    "dashboard": {"type": "object", "description": "Grafana dashboard JSON with uid, title, panels."},
                    "message": {"type": "string", "description": "Optional commit message."},
                    "overwrite": {"type": "boolean", "description": "Whether to overwrite existing dashboard."},
                },
                "required": ["dashboard"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_alert_rules",
            "description": "List Grafana alerting rules and their current firing/normal state.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]

# --- Deterministic PromQL Mini-Evaluator ---

_MATCHER_RE = re.compile(r'([a-zA-Z_:][a-zA-Z0-9_:]*)\s*(=~|!~|!=|=)\s*"((?:\\.|[^"\\])*)"')


def _series_matches(labels: dict[str, str], matchers: list[tuple[str, str, str]]) -> bool:
    for name, op, val in matchers:
        actual = labels.get(name, "")
        if op == "=" and actual != val:
            return False
        if op == "!=" and actual == val:
            return False
        if op == "=~":
            try:
                if not re.fullmatch(val, actual):
                    return False
            except re.error:
                return False
        if op == "!~":
            try:
                if re.fullmatch(val, actual):
                    return False
            except re.error:
                return False
    return True


def _strip_outer_parens(expr: str) -> str:
    s = expr.strip()
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        closes_at_end = True
        in_q = False
        esc = False
        for i, ch in enumerate(s):
            if esc:
                esc = False
                continue
            if in_q:
                if ch == "\\":
                    esc = True
                elif ch == '"':
                    in_q = False
                continue
            if ch == '"':
                in_q = True
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    closes_at_end = False
                    break
        if closes_at_end and depth == 0:
            s = s[1:-1].strip()
        else:
            break
    return s


def _split_top_level_binop(expr: str, ops: tuple[str, ...]) -> tuple[str, str, str] | None:
    """Split expr on the rightmost top-level binary operator in ops."""
    depth_p = depth_b = depth_s = 0
    in_q = False
    esc = False
    candidates: list[tuple[int, str]] = []
    for i, ch in enumerate(expr):
        if esc:
            esc = False
            continue
        if in_q:
            if ch == "\\":
                esc = True
            elif ch == '"':
                in_q = False
            continue
        if ch == '"':
            in_q = True
        elif ch == "(":
            depth_p += 1
        elif ch == ")":
            depth_p -= 1
        elif ch == "{":
            depth_b += 1
        elif ch == "}":
            depth_b -= 1
        elif ch == "[":
            depth_s += 1
        elif ch == "]":
            depth_s -= 1
        elif depth_p == 0 and depth_b == 0 and depth_s == 0 and ch in ops:
            # Skip unary minus at start
            if ch == "-" and expr[:i].strip() == "":
                continue
            candidates.append((i, ch))
    if not candidates:
        return None
    pos, op = candidates[-1]
    return expr[:pos].strip(), op, expr[pos + 1 :].strip()


def _split_top_level_args(args_str: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth_p = depth_b = depth_s = 0
    in_q = False
    esc = False
    for ch in args_str:
        if esc:
            esc = False
            buf.append(ch)
            continue
        if in_q:
            if ch == "\\":
                esc = True
            elif ch == '"':
                in_q = False
            buf.append(ch)
            continue
        if ch == '"':
            in_q = True
            buf.append(ch)
        elif ch == "(":
            depth_p += 1
            buf.append(ch)
        elif ch == ")":
            depth_p -= 1
            buf.append(ch)
        elif ch == "{":
            depth_b += 1
            buf.append(ch)
        elif ch == "}":
            depth_b -= 1
            buf.append(ch)
        elif ch == "[":
            depth_s += 1
            buf.append(ch)
        elif ch == "]":
            depth_s -= 1
            buf.append(ch)
        elif ch == "," and depth_p == 0 and depth_b == 0 and depth_s == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf).strip())
    return parts


def _label_key(labels: dict[str, str]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted(labels.items()))


def _parse_range_seconds(rng: str) -> float:
    m = re.fullmatch(r"(\d+)([smhdwy])", rng.strip())
    if not m:
        return 300.0
    n = float(m.group(1))
    unit = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800, "y": 31536000}[m.group(2)]
    return n * unit


def _eval_vector_selector(expr: str, is_rate: bool, range_s: float = 300.0, is_increase: bool = False) -> list[dict[str, Any]]:
    m = re.fullmatch(r"([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?", expr.strip())
    if not m:
        raise ValueError(f"unsupported selector syntax: {expr!r}")
    metric = m.group(1)
    matcher_str = m.group(2) or ""
    if metric not in METRICS_STORE:
        hint = _METRIC_HINTS.get(metric, "Call list_prometheus_metric_names to discover available metrics.")
        raise KeyError(f"metric '{metric}' not found. {hint}")

    matchers = [(mm.group(1), mm.group(2), mm.group(3)) for mm in _MATCHER_RE.finditer(matcher_str)]
    spec = METRICS_STORE[metric]
    out: list[dict[str, Any]] = []
    for s in spec["series"]:
        if _series_matches(s["labels"], matchers):
            if is_increase:
                base = s.get("rate", s.get("value", 0.0))
                val = base * range_s
            elif is_rate:
                val = s.get("rate", s.get("value", 0.0))
            else:
                val = s.get("value", s.get("rate", 0.0))
            out.append({"metric": dict(s["labels"]), "value": float(val)})
    return out


def _apply_binop(lhs: list[dict[str, Any]], op: str, rhs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def _calc(a: float, b: float) -> float:
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if op == "/":
            return a / b if b != 0 else float("nan")
        raise ValueError(f"unsupported operator {op}")

    # Scalar broadcasting
    lhs_scalar = len(lhs) == 1 and not lhs[0]["metric"]
    rhs_scalar = len(rhs) == 1 and not rhs[0]["metric"]
    if lhs_scalar and rhs_scalar:
        return [{"metric": {}, "value": _calc(lhs[0]["value"], rhs[0]["value"])}]
    if rhs_scalar:
        b = rhs[0]["value"]
        return [{"metric": dict(x["metric"]), "value": _calc(x["value"], b)} for x in lhs]
    if lhs_scalar:
        a = lhs[0]["value"]
        return [{"metric": dict(x["metric"]), "value": _calc(a, x["value"])} for x in rhs]

    # Match on exact label sets
    rhs_map = {_label_key(x["metric"]): x["value"] for x in rhs}
    out: list[dict[str, Any]] = []
    for x in lhs:
        k = _label_key(x["metric"])
        if k in rhs_map:
            out.append({"metric": dict(x["metric"]), "value": _calc(x["value"], rhs_map[k])})
    return out


def _histogram_quantile(q: float, samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Group by all labels except 'le'
    groups: dict[tuple[tuple[str, str], ...], list[tuple[float, float]]] = {}
    for s in samples:
        le_raw = s["metric"].get("le")
        if le_raw is None:
            continue
        le = float("inf") if le_raw == "+Inf" else float(le_raw)
        g_labels = {k: v for k, v in s["metric"].items() if k != "le"}
        groups.setdefault(_label_key(g_labels), []).append((le, s["value"]))

    out: list[dict[str, Any]] = []
    for g_key, buckets in groups.items():
        buckets.sort(key=lambda pair: pair[0])
        if not buckets:
            continue
        total = buckets[-1][1]
        if total <= 0:
            out.append({"metric": dict(g_key), "value": float("nan")})
            continue
        rank = q * total
        prev_le = 0.0
        prev_val = 0.0
        result_val = buckets[-1][0]
        for le, val in buckets:
            if math.isinf(le):
                result_val = prev_le
                break
            if val >= rank:
                denom = val - prev_val
                if denom <= 0:
                    result_val = le
                else:
                    result_val = prev_le + (le - prev_le) * (rank - prev_val) / denom
                break
            prev_le = le
            prev_val = val
        out.append({"metric": dict(g_key), "value": result_val})
    return out


def _extract_balanced_call(s: str, allowed_names: set[str]) -> tuple[str, str, str, str | None, str | None] | None:
    """Match `name [by|without (...)] (args) [by|without (...)]` using balanced parens.

    Returns (name, inner_args, trailing, mod_type, mod_labels_raw) or None.
    """
    m = re.match(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*", s)
    if not m or m.group(1) not in allowed_names:
        return None
    name = m.group(1)
    pos = m.end()
    mod_type: str | None = None
    mod_labels_raw: str | None = None

    # Optional leading modifier: sum by (le) (...)
    m_pre = re.match(r"(by|without)\s*\(([^)]*)\)\s*", s[pos:])
    if m_pre:
        mod_type = m_pre.group(1)
        mod_labels_raw = m_pre.group(2)
        pos += m_pre.end()

    if pos >= len(s) or s[pos] != "(":
        return None
    # Find matching closing paren
    depth = 0
    in_q = False
    esc = False
    close_pos = -1
    for i in range(pos, len(s)):
        ch = s[i]
        if esc:
            esc = False
            continue
        if in_q:
            if ch == "\\":
                esc = True
            elif ch == '"':
                in_q = False
            continue
        if ch == '"':
            in_q = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                close_pos = i
                break
    if close_pos == -1:
        return None

    inner = s[pos + 1 : close_pos].strip()
    rest = s[close_pos + 1 :].strip()

    # Optional trailing modifier: sum(...) by (le)
    if rest and mod_type is None:
        m_post = re.fullmatch(r"(by|without)\s*\(([^)]*)\)", rest)
        if m_post:
            mod_type = m_post.group(1)
            mod_labels_raw = m_post.group(2)
            rest = ""

    return name, inner, rest, mod_type, mod_labels_raw


def _eval_promql(expr: str) -> list[dict[str, Any]]:
    s = _strip_outer_parens(expr)
    if not s:
        raise ValueError("empty PromQL expression")

    # Numeric literal
    if re.fullmatch(r"-?\d+(?:\.\d+)?", s):
        return [{"metric": {}, "value": float(s)}]

    # Binary +/- (lowest precedence)
    split_add = _split_top_level_binop(s, ("+", "-"))
    if split_add:
        l_s, op, r_s = split_add
        return _apply_binop(_eval_promql(l_s), op, _eval_promql(r_s))

    # Binary */ (higher precedence)
    split_mul = _split_top_level_binop(s, ("*", "/"))
    if split_mul:
        l_s, op, r_s = split_mul
        return _apply_binop(_eval_promql(l_s), op, _eval_promql(r_s))

    # Aggregators with optional leading or trailing `by (...)` / `without (...)`
    agg_match = _extract_balanced_call(s, {"sum", "avg", "min", "max", "count", "topk", "bottomk"})
    if agg_match and agg_match[2] == "":
        op, inner_str, _rest, mod_type, mod_labels_raw = agg_match
        mod_labels = {x.strip() for x in (mod_labels_raw or "").split(",") if x.strip()}
        inner_args = _split_top_level_args(inner_str)

        if op in ("topk", "bottomk"):
            if len(inner_args) != 2:
                raise ValueError(f"{op}() expects 2 arguments")
            k = int(float(_eval_promql(inner_args[0])[0]["value"]))
            vec = _eval_promql(inner_args[1])
            vec.sort(key=lambda x: x["value"], reverse=(op == "topk"))
            return vec[:k]

        vec = _eval_promql(inner_args[0])
        if not vec:
            return []
        groups: dict[tuple[tuple[str, str], ...], list[float]] = {}
        for item in vec:
            if mod_type == "by":
                g_lbl = {k: v for k, v in item["metric"].items() if k in mod_labels}
            elif mod_type == "without":
                g_lbl = {k: v for k, v in item["metric"].items() if k not in mod_labels}
            else:
                g_lbl = {}
            groups.setdefault(_label_key(g_lbl), []).append(item["value"])

        out: list[dict[str, Any]] = []
        for g_key, vals in groups.items():
            if op == "sum":
                agg_val = sum(vals)
            elif op == "avg":
                agg_val = sum(vals) / len(vals)
            elif op == "min":
                agg_val = min(vals)
            elif op == "max":
                agg_val = max(vals)
            elif op == "count":
                agg_val = float(len(vals))
            else:
                agg_val = sum(vals)
            out.append({"metric": dict(g_key), "value": agg_val})
        return out

    # rate / irate / increase
    rate_match = _extract_balanced_call(s, {"rate", "irate", "increase"})
    if rate_match and rate_match[2] == "" and rate_match[3] is None:
        fn, inner_raw, _rest, _mt, _ml = rate_match
        m_rng = re.fullmatch(r"(.*)\[\s*(\d+[smhdwy])\s*\]", inner_raw, flags=re.DOTALL)
        if m_rng:
            inner, rng = m_rng.group(1).strip(), m_rng.group(2)
            return _eval_vector_selector(inner, is_rate=(fn != "increase"), range_s=_parse_range_seconds(rng), is_increase=(fn == "increase"))

    # histogram_quantile(q, vec)
    hq_match = _extract_balanced_call(s, {"histogram_quantile"})
    if hq_match and hq_match[2] == "" and hq_match[3] is None:
        args = _split_top_level_args(hq_match[1])
        if len(args) != 2:
            raise ValueError("histogram_quantile expects 2 arguments: (quantile, vector)")
        q = float(args[0])
        vec = _eval_promql(args[1])
        return _histogram_quantile(q, vec)

    # Plain instant vector selector
    return _eval_vector_selector(s, is_rate=False)


# --- MockGrafanaMCP Engine ---

class MockGrafanaMCP:
    """In-process deterministic mock Grafana MCP server with call recording."""

    def __init__(self) -> None:
        self.dashboards: dict[str, dict[str, Any]] = _initial_dashboards()
        self.call_history: list[ToolCallRecord] = []
        self._step_counter = 0

    def reset(self) -> None:
        self.dashboards = _initial_dashboards()
        self.call_history.clear()
        self._step_counter = 0

    def get_tools(self) -> list[dict[str, Any]]:
        return copy.deepcopy(OPENAI_TOOLS)

    def execute_tool(self, name: str, arguments: dict[str, Any] | None = None, *, step: int | None = None) -> dict[str, Any]:
        args = dict(arguments or {})
        self._step_counter += 1
        rec_step = step if step is not None else self._step_counter

        is_error = False
        error_kind: str | None = None
        try:
            result = self._dispatch(name, args)
            if isinstance(result, dict) and result.get("isError"):
                is_error = True
                error_kind = str(result.get("error_kind", "tool_error"))
        except Exception as exc:
            is_error = True
            error_kind = "exception"
            result = {"isError": True, "error_kind": error_kind, "error": str(exc)}

        self.call_history.append(
            ToolCallRecord(
                tool_name=name,
                arguments=args,
                result=copy.deepcopy(result),
                is_error=is_error,
                error_kind=error_kind,
                step=rec_step,
            )
        )
        return result

    def _dispatch(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "list_datasources":
            return {"datasources": copy.deepcopy(DATASOURCES)}

        if name == "list_prometheus_metric_names":
            ds = args.get("datasourceUid", "prom-prod-main")
            if ds != "prom-prod-main":
                return {
                    "isError": True,
                    "error_kind": "invalid_datasource",
                    "error": f"Datasource '{ds}' is not a valid Prometheus datasource. Call list_datasources to find valid UIDs.",
                }
            pattern = args.get("regex", "")
            names = sorted(METRICS_STORE.keys())
            if pattern:
                try:
                    rx = re.compile(pattern)
                    names = [n for n in names if rx.search(n)]
                except re.error:
                    names = [n for n in names if pattern in n]
            return {"metrics": names, "count": len(names)}

        if name == "list_prometheus_label_values":
            label_name = args.get("labelName", "")
            metric_filter = args.get("metric")
            if not label_name:
                return {"isError": True, "error_kind": "missing_arg", "error": "labelName is required"}
            vals: set[str] = set()
            for m_name, spec in METRICS_STORE.items():
                if metric_filter and m_name != metric_filter:
                    continue
                for s in spec["series"]:
                    if label_name in s["labels"]:
                        vals.add(s["labels"][label_name])
            return {"labelName": label_name, "values": sorted(vals)}

        if name == "query_prometheus":
            ds = args.get("datasourceUid", "prom-prod-main")
            if ds != "prom-prod-main":
                return {
                    "isError": True,
                    "error_kind": "invalid_datasource",
                    "error": f"Unknown Prometheus datasource UID '{ds}'. Call list_datasources to discover valid UIDs.",
                }
            expr = args.get("expr") or args.get("query") or ""
            info = extract_promql_info(expr)
            if not info.valid:
                return {
                    "isError": True,
                    "error_kind": "promql_syntax_error",
                    "error": f"PromQL parse error: {info.error}. Check parentheses, braces, and range selectors like [5m].",
                    "expr": expr,
                }
            try:
                samples = _eval_promql(expr)
            except KeyError as exc:
                return {
                    "isError": True,
                    "error_kind": "metric_not_found",
                    "error": str(exc),
                    "expr": expr,
                }
            except ValueError as exc:
                return {
                    "isError": True,
                    "error_kind": "promql_eval_error",
                    "error": f"PromQL evaluation error: {exc}",
                    "expr": expr,
                }
            formatted = [
                {"metric": s["metric"], "value": [EVAL_TIMESTAMP_EPOCH, f"{s['value']:.6g}"]}
                for s in samples
            ]
            return {
                "status": "success",
                "data": {"resultType": "vector", "result": formatted},
                "window": {"start": EVAL_WINDOW_START, "end": EVAL_WINDOW_END},
            }

        if name == "list_loki_label_names":
            ds = args.get("datasourceUid", "loki-prod-main")
            if ds != "loki-prod-main":
                return {
                    "isError": True,
                    "error_kind": "invalid_datasource",
                    "error": f"Unknown Loki datasource UID '{ds}'. Call list_datasources to discover valid UIDs.",
                }
            return {"labels": list(LOKI_LABELS)}

        if name == "query_loki_logs":
            ds = args.get("datasourceUid", "loki-prod-main")
            if ds != "loki-prod-main":
                return {
                    "isError": True,
                    "error_kind": "invalid_datasource",
                    "error": f"Unknown Loki datasource UID '{ds}'. Call list_datasources to discover valid UIDs.",
                }
            logql = args.get("logql") or args.get("query") or ""
            limit = int(args.get("limit") or 50)
            info = parse_logql(logql)
            if not info.valid:
                return {
                    "isError": True,
                    "error_kind": "logql_syntax_error",
                    "error": f"LogQL parse error: {info.error}",
                    "logql": logql,
                }
            # Warn on unknown stream label names (realistic error-recovery trigger!)
            unknown_labels = [lbl for lbl in info.stream_labels if lbl not in LOKI_LABELS]
            if unknown_labels:
                return {
                    "isError": True,
                    "error_kind": "unknown_loki_label",
                    "error": f"Unknown Loki stream label(s): {unknown_labels}. Call list_loki_label_names to discover valid labels ({list(LOKI_LABELS)}).",
                    "logql": logql,
                }

            # Filter logs
            matched: list[dict[str, Any]] = []
            # Parse exact matchers from selector
            sel_match = re.search(r"\{([^{}]*)\}", logql)
            sel_matchers = [(m.group(1), m.group(2), m.group(3)) for m in _MATCHER_RE.finditer(sel_match.group(1) if sel_match else "")]
            for entry in LOGS_STORE:
                if not _series_matches(entry["labels"], sel_matchers):
                    continue
                ok = True
                for op, text in info.line_filters:
                    if op == "|=" and text not in entry["line"]:
                        ok = False
                    elif op == "!=" and text in entry["line"]:
                        ok = False
                    elif op == "|~" and not re.search(text, entry["line"]):
                        ok = False
                    elif op == "!~" and re.search(text, entry["line"]):
                        ok = False
                if ok:
                    matched.append(entry)

            # Handle count_over_time / rate metric queries
            if info.metric_functions:
                val = float(len(matched))
                if "rate" in info.metric_functions:
                    val = round(len(matched) / 300.0, 6)
                return {
                    "status": "success",
                    "resultType": "vector",
                    "query": logql,
                    "count": len(matched),
                    "data": {
                        "result": [
                            {
                                "metric": {k: next(iter(v)) for k, v in info.stream_labels.items()},
                                "value": [EVAL_TIMESTAMP_EPOCH, str(val)],
                            }
                        ]
                    },
                    "matched_lines": matched[:limit],
                }

            return {
                "status": "success",
                "resultType": "streams",
                "query": logql,
                "count": len(matched),
                "logs": matched[:limit],
            }

        if name == "search_traces":
            ds = args.get("datasourceUid", "tempo-prod-main")
            if ds != "tempo-prod-main":
                return {
                    "isError": True,
                    "error_kind": "invalid_datasource",
                    "error": f"Unknown Tempo datasource UID '{ds}'. Call list_datasources to discover valid UIDs.",
                }
            q = args.get("q") or args.get("query") or ""
            limit = int(args.get("limit") or 20)
            info = parse_traceql(q)
            if not info.valid:
                return {
                    "isError": True,
                    "error_kind": "traceql_syntax_error",
                    "error": f"TraceQL parse error: {info.error}",
                    "q": q,
                }
            matches = [t for t in TRACES_STORE.values() if _trace_matches(t, info, q)]
            summaries = [
                {
                    "traceID": t["traceID"],
                    "rootServiceName": t["rootServiceName"],
                    "rootTraceName": t["rootTraceName"],
                    "durationMs": t["durationMs"],
                    "status": t["status"],
                    "startTime": t["startTime"],
                    "services": sorted({sp["attributes"].get("resource.service.name", "") for sp in t["spans"]}),
                }
                for t in matches[:limit]
            ]
            return {"traces": summaries, "count": len(matches), "q": q}

        if name == "get_trace":
            ds = args.get("datasourceUid", "tempo-prod-main")
            if ds != "tempo-prod-main":
                return {
                    "isError": True,
                    "error_kind": "invalid_datasource",
                    "error": f"Unknown Tempo datasource UID '{ds}'. Call list_datasources to discover valid UIDs.",
                }
            tid = args.get("traceId") or args.get("trace_id") or ""
            if tid not in TRACES_STORE:
                return {
                    "isError": True,
                    "error_kind": "trace_not_found",
                    "error": f"Trace '{tid}' not found. Call search_traces with a TraceQL query to discover valid trace IDs.",
                }
            return {"trace": copy.deepcopy(TRACES_STORE[tid])}

        if name == "get_dashboard_by_uid":
            uid = args.get("uid", "")
            if uid not in self.dashboards:
                return {
                    "isError": True,
                    "error_kind": "dashboard_not_found",
                    "error": f"Dashboard '{uid}' not found. Existing UIDs: {sorted(self.dashboards.keys())}",
                }
            return {"dashboard": copy.deepcopy(self.dashboards[uid]), "meta": {"uid": uid, "version": self.dashboards[uid].get("version", 1)}}

        if name == "update_dashboard":
            dash = args.get("dashboard")
            if not isinstance(dash, dict):
                return {"isError": True, "error_kind": "invalid_dashboard", "error": "'dashboard' must be a JSON object"}
            if "dashboard" in dash and "panels" not in dash and isinstance(dash["dashboard"], dict):
                dash = dash["dashboard"]
            uid = dash.get("uid")
            title = dash.get("title")
            if not isinstance(uid, str) or not uid.strip():
                return {"isError": True, "error_kind": "invalid_dashboard", "error": "Dashboard JSON must include a non-empty 'uid'"}
            if not isinstance(title, str) or not title.strip():
                return {"isError": True, "error_kind": "invalid_dashboard", "error": "Dashboard JSON must include a non-empty 'title'"}
            prev = self.dashboards.get(uid)
            saved = copy.deepcopy(dash)
            saved["version"] = (prev.get("version", 1) + 1) if prev else 1
            self.dashboards[uid] = saved
            return {
                "status": "success",
                "uid": uid,
                "version": saved["version"],
                "panelCount": len(saved.get("panels", [])),
                "url": f"/d/{uid}",
            }

        if name == "list_alert_rules":
            return {"alerts": copy.deepcopy(ALERT_RULES), "firingCount": sum(1 for a in ALERT_RULES if a["state"] == "firing")}

        return {
            "isError": True,
            "error_kind": "unknown_tool",
            "error": f"Unknown tool '{name}'. Available tools: {[t['function']['name'] for t in OPENAI_TOOLS]}",
        }


def _parse_duration_ms(raw: str) -> float:
    m = re.fullmatch(r"(\d+(?:\.\d+)?)(ns|us|µs|ms|s|m|h)?", raw.strip())
    if not m:
        return 0.0
    val = float(m.group(1))
    unit = m.group(2) or "ms"
    factor = {"ns": 1e-6, "us": 1e-3, "µs": 1e-3, "ms": 1.0, "s": 1000.0, "m": 60_000.0, "h": 3_600_000.0}[unit]
    return val * factor


def _trace_matches(trace: dict[str, Any], info: Any, raw_q: str) -> bool:
    """Evaluate a parsed TraceQL query loosely-but-faithfully against a trace dict."""
    # Check structural chain like { resource.service.name="a" } >> { resource.service.name="b" }
    spansets = re.findall(r"\{([^{}]*)\}", raw_q)
    if ">>" in info.structural_ops and len(spansets) >= 2:
        span_by_id = {sp["spanID"]: sp for sp in trace["spans"]}

        def _is_descendant(anc_id: str, desc_sp: dict[str, Any]) -> bool:
            cur = desc_sp.get("parentSpanID")
            while cur:
                if cur == anc_id:
                    return True
                parent = span_by_id.get(cur)
                cur = parent.get("parentSpanID") if parent else None
            return False

        p0 = parse_traceql("{" + spansets[0] + "}")
        p1 = parse_traceql("{" + spansets[1] + "}")
        s0_matches = [sp for sp in trace["spans"] if _span_matches(trace, sp, p0)]
        s1_matches = [sp for sp in trace["spans"] if _span_matches(trace, sp, p1)]
        return any(_is_descendant(a["spanID"], b) for a in s0_matches for b in s1_matches)

    return any(_span_matches(trace, sp, info) for sp in trace["spans"])


def _span_matches(trace: dict[str, Any], span: dict[str, Any], info: Any) -> bool:
    for attr, preds in info.attributes.items():
        for op, val in preds:
            if attr == "status":
                actual = span.get("status", "")
                if op == "=" and actual != val:
                    return False
                if op == "!=" and actual == val:
                    return False
            elif attr in ("duration", "traceDuration"):
                actual_ms = trace["durationMs"] if attr == "traceDuration" else span["durationMs"]
                target_ms = _parse_duration_ms(val)
                if op == ">" and not (actual_ms > target_ms):
                    return False
                if op == ">=" and not (actual_ms >= target_ms):
                    return False
                if op == "<" and not (actual_ms < target_ms):
                    return False
                if op == "<=" and not (actual_ms <= target_ms):
                    return False
                if op == "=" and not (actual_ms == target_ms):
                    return False
            elif attr == "rootServiceName":
                if op == "=" and trace.get("rootServiceName") != val:
                    return False
            elif attr == "name":
                if op == "=" and span.get("name") != val:
                    return False
                if op == "=~" and not re.search(val, span.get("name", "")):
                    return False
            else:
                actual = span.get("attributes", {}).get(attr)
                if actual is None:
                    return False
                if op == "=" and str(actual) != str(val):
                    return False
                if op == "!=" and str(actual) == str(val):
                    return False
                if op == "=~" and not re.search(str(val), str(actual)):
                    return False
    return True


def create_mcp_http_app(engine: MockGrafanaMCP | None = None):
    """Create an optional FastAPI streamable-http / JSON-RPC wrapper around MockGrafanaMCP."""
    from fastapi import FastAPI

    mcp = engine or MockGrafanaMCP()
    app = FastAPI(title="Mock Grafana MCP Server")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/tools")
    def tools() -> dict[str, Any]:
        return {"tools": mcp.get_tools()}

    @app.post("/call")
    def call(payload: dict[str, Any]) -> dict[str, Any]:
        name = str(payload.get("name", ""))
        args = payload.get("arguments") or {}
        return mcp.execute_tool(name, args)

    @app.post("/mcp")
    def jsonrpc(payload: dict[str, Any]) -> dict[str, Any]:
        req_id = payload.get("id")
        method = payload.get("method")
        params = payload.get("params") or {}
        if method == "tools/list":
            tool_list = [
                {
                    "name": t["function"]["name"],
                    "description": t["function"]["description"],
                    "inputSchema": t["function"]["parameters"],
                }
                for t in mcp.get_tools()
            ]
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tool_list}}
        if method == "tools/call":
            res = mcp.execute_tool(params.get("name", ""), params.get("arguments") or {})
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(res)}],
                    "isError": bool(res.get("isError")),
                },
            }
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown method {method}"}}

    return app
