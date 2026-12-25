"""Procedural + scenario-based synthetic Grafana MCP trajectory generator.

Produces 100% clean, verified, multi-turn text-only observability trajectories
covering all 6 task categories:
  1. promql_authoring: metric/label discovery -> PromQL authoring & verification
  2. logql_analysis: Loki label discovery -> LogQL filtering/aggregations
  3. traceql_tracing: Tempo trace search -> TraceQL + span inspection
  4. dashboard_authoring: Grafana dashboard JSON creation & panel fixes
  5. incident_rca: multi-signal triage (metrics -> logs -> traces -> grounded RCA)
  6. error_recovery: tool failure -> diagnose -> discovery -> fixed call -> success

STRICT ANTI-LEAKAGE:
All services, domains, metrics, dashboards, and timestamps are disjoint from the
eval benchmark services (`checkout`, `payments`, `inventory`, `api-gateway`).

LICENSE COMPLIANCE (Fermion Community License 1.1 §4.1):
Zero outputs from Neutrino-2 or any proprietary model are ever used here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

try:
    import promql_parser
except ImportError:  # pragma: no cover - verified once .venv is installed
    promql_parser = None  # type: ignore[assignment]


SOURCE_TAG = "synthetic_procedural_o11y_v1"

SYSTEM_PROMPT = (
    "You are an observability SRE assistant connected to Grafana MCP tools for "
    "Prometheus, Loki, Tempo, and Grafana dashboards. Always discover available "
    "datasources, metrics, and labels before authoring queries when uncertain. "
    "If a tool returns an error or empty result, inspect the error, call a "
    "discovery tool if needed, fix the query, and retry. Base every number, "
    "root cause, and recommendation strictly on tool outputs."
)

# Forbidden eval terms kept strictly disjoint from all synthetic training data.
# Includes full inventory reported by grader (#6).
FORBIDDEN_EVAL_SERVICES = frozenset(
    {
        # Services
        "checkout",
        "checkout-service",
        "payments",
        "payments-service",
        "payment-service",
        "inventory",
        "inventory-service",
        "api-gateway",
        "apigateway",
        # Namespaces
        "prod-commerce",
        "prod-edge",
        # Metrics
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
        # Datasource UIDs
        "prom-prod-main",
        "loki-prod-main",
        "tempo-prod-main",
        # Dashboard UIDs
        "commerce-overview",
        "payments-slo",
        "checkout-latency-fixed",
        "inventory-health",
        # Trace IDs
        "tr-chk-oom-001",
        "tr-chk-pay-001",
        "tr-e2e-001",
        "tr-e2e-002",
        "tr-inv-ok-001",
        "tr-inv-dl-001",
        # Alerts
        "checkouthigherrorrate",
        "paymentsdbpoolexhausted",
        "checkoutpodoomkilled",
        "apigatewayhighlatency",
        # Eval time window
        "2026-12-20t14:00:00z",
        "2026-12-20t15:00:00z",
    }
)

CATEGORIES = (
    "promql_authoring",
    "logql_analysis",
    "traceql_tracing",
    "dashboard_authoring",
    "incident_rca",
    "error_recovery",
)

# OpenAI function-calling schema matching standard mcp-grafana tools.
DEFAULT_MCP_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_datasources",
            "description": "List configured Grafana datasources with their uid, name, and type.",
            "parameters": {
                "type": "object",
                "properties": {
                    "type": {
                        "type": "string",
                        "description": "Optional datasource type filter (prometheus, loki, tempo).",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_prometheus_metric_names",
            "description": "List Prometheus metric names matching an optional regex.",
            "parameters": {
                "type": "object",
                "properties": {
                    "datasourceUid": {"type": "string"},
                    "regex": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["datasourceUid"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_prometheus_label_values",
            "description": "List values for a Prometheus label name.",
            "parameters": {
                "type": "object",
                "properties": {
                    "datasourceUid": {"type": "string"},
                    "labelName": {"type": "string"},
                    "matches": {"type": "string"},
                },
                "required": ["datasourceUid", "labelName"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_prometheus",
            "description": "Execute an instant or range PromQL query against a Prometheus datasource.",
            "parameters": {
                "type": "object",
                "properties": {
                    "datasourceUid": {"type": "string"},
                    "expr": {"type": "string"},
                    "queryType": {"type": "string", "enum": ["instant", "range"]},
                    "startTime": {"type": "string"},
                    "endTime": {"type": "string"},
                    "stepSeconds": {"type": "integer"},
                },
                "required": ["datasourceUid", "expr"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_loki_label_names",
            "description": "List available label names in a Loki datasource.",
            "parameters": {
                "type": "object",
                "properties": {
                    "datasourceUid": {"type": "string"},
                },
                "required": ["datasourceUid"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_loki_logs",
            "description": "Run a LogQL log or metric query against a Loki datasource.",
            "parameters": {
                "type": "object",
                "properties": {
                    "datasourceUid": {"type": "string"},
                    "logql": {"type": "string"},
                    "startRfc3339": {"type": "string"},
                    "endRfc3339": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["datasourceUid", "logql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_traces",
            "description": "Search Tempo traces using a TraceQL query expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "datasourceUid": {"type": "string"},
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["datasourceUid", "query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_trace",
            "description": "Retrieve full span details for a Tempo trace ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "datasourceUid": {"type": "string"},
                    "traceId": {"type": "string"},
                },
                "required": ["datasourceUid", "traceId"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_dashboard_by_uid",
            "description": "Fetch a Grafana dashboard JSON model by its UID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "uid": {"type": "string"},
                },
                "required": ["uid"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_dashboard",
            "description": "Create or update a Grafana dashboard JSON model.",
            "parameters": {
                "type": "object",
                "properties": {
                    "dashboard": {"type": "object"},
                    "message": {"type": "string"},
                    "overwrite": {"type": "boolean"},
                },
                "required": ["dashboard"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_alert_rules",
            "description": "List Grafana alerting rules and their current firing state.",
            "parameters": {
                "type": "object",
                "properties": {
                    "folderUid": {"type": "string"},
                },
            },
        },
    },
]


@dataclass(frozen=True)
class ServiceProfile:
    name: str
    namespace: str
    cluster: str
    req_metric: str
    hist_metric: str
    status_label: str
    error_values: tuple[str, ...]
    route_label: str
    routes: tuple[str, ...]
    queue_metric: str
    pool_inuse_metric: str
    pool_max_metric: str
    domain_hint: str
    db_peer: str
    upstream_peer: str


SYNTH_SERVICES: tuple[ServiceProfile, ...] = (
    ServiceProfile(
        name="auth-proxy",
        namespace="identity",
        cluster="mesh-east-1",
        req_metric="auth_token_validations_total",
        hist_metric="auth_token_latency_seconds_bucket",
        status_label="outcome",
        error_values=("500", "503", "denied_error"),
        route_label="endpoint",
        routes=("/oauth/token", "/jwks", "/introspect"),
        queue_metric="auth_refresh_queue_depth",
        pool_inuse_metric="auth_redis_pool_inuse",
        pool_max_metric="auth_redis_pool_max",
        domain_hint="token verification and JWKS signing proxy",
        db_peer="identity-redis",
        upstream_peer="oidc-signer",
    ),
    ServiceProfile(
        name="billing-ledger",
        namespace="finance-core",
        cluster="mesh-west-2",
        req_metric="ledger_entries_committed_total",
        hist_metric="ledger_commit_seconds_bucket",
        status_label="status_code",
        error_values=("500", "504"),
        route_label="handler",
        routes=("/journal/post", "/journal/reverse", "/balance/snapshot"),
        queue_metric="ledger_reconcile_backlog",
        pool_inuse_metric="ledger_pg_pool_active",
        pool_max_metric="ledger_pg_pool_limit",
        domain_hint="double-entry accounting ledger",
        db_peer="ledger-postgres-primary",
        upstream_peer="fx-rate-cache",
    ),
    ServiceProfile(
        name="catalog-sync",
        namespace="merch-data",
        cluster="mesh-central-1",
        req_metric="catalog_sync_records_total",
        hist_metric="catalog_sync_duration_seconds_bucket",
        status_label="code",
        error_values=("500", "502"),
        route_label="feed_type",
        routes=("sku-delta", "price-bulk", "media-manifest"),
        queue_metric="catalog_sync_lag_items",
        pool_inuse_metric="catalog_worker_slots_busy",
        pool_max_metric="catalog_worker_slots_total",
        domain_hint="product feed replication pipeline",
        db_peer="catalog-opensearch",
        upstream_peer="erp-connector",
    ),
    ServiceProfile(
        name="edge-router",
        namespace="ingress-sys",
        cluster="edge-eu-1",
        req_metric="edge_ingress_requests_total",
        hist_metric="edge_ingress_duration_seconds_bucket",
        status_label="http_code",
        error_values=("502", "503", "504"),
        route_label="route_group",
        routes=("public-graphql", "partner-rest", "static-assets"),
        queue_metric="edge_listener_backlog",
        pool_inuse_metric="edge_upstream_conns_active",
        pool_max_metric="edge_upstream_conns_limit",
        domain_hint="regional L7 ingress router",
        db_peer="route-config-etcd",
        upstream_peer="waf-filter",
    ),
    ServiceProfile(
        name="search-indexer",
        namespace="discovery",
        cluster="mesh-east-2",
        req_metric="indexer_docs_processed_total",
        hist_metric="indexer_batch_duration_seconds_bucket",
        status_label="result",
        error_values=("failed", "timeout"),
        route_label="index_name",
        routes=("articles-v3", "profiles-v2", "listings-v4"),
        queue_metric="indexer_pending_batches",
        pool_inuse_metric="indexer_bulk_threads_busy",
        pool_max_metric="indexer_bulk_threads_max",
        domain_hint="near-real-time document indexing worker",
        db_peer="elastic-shards-01",
        upstream_peer="doc-enricher",
    ),
    ServiceProfile(
        name="mailer-worker",
        namespace="messaging",
        cluster="mesh-us-1",
        req_metric="mailer_dispatches_total",
        hist_metric="mailer_smtp_seconds_bucket",
        status_label="status",
        error_values=("bounced_5xx", "timeout"),
        route_label="template",
        routes=("welcome", "digest-weekly", "security-alert"),
        queue_metric="mailer_queue_depth",
        pool_inuse_metric="mailer_smtp_conns_inuse",
        pool_max_metric="mailer_smtp_conns_max",
        domain_hint="outbound email dispatch worker",
        db_peer="smtp-relay-pool",
        upstream_peer="template-store",
    ),
    ServiceProfile(
        name="media-transcoder",
        namespace="media-ops",
        cluster="gpu-west-1",
        req_metric="transcoder_jobs_total",
        hist_metric="transcoder_frame_seconds_bucket",
        status_label="outcome",
        error_values=("oom_error", "codec_error"),
        route_label="profile",
        routes=("h264-1080p", "av1-720p", "thumb-webp"),
        queue_metric="transcoder_queued_clips",
        pool_inuse_metric="transcoder_gpu_slots_used",
        pool_max_metric="transcoder_gpu_slots_total",
        domain_hint="video transcoding pipeline",
        db_peer="object-blob-store",
        upstream_peer="manifest-packager",
    ),
    ServiceProfile(
        name="quota-enforcer",
        namespace="traffic-ctrl",
        cluster="mesh-eu-2",
        req_metric="quota_decisions_total",
        hist_metric="quota_check_seconds_bucket",
        status_label="decision_code",
        error_values=("error_500", "store_timeout"),
        route_label="tier",
        routes=("enterprise", "standard", "sandbox"),
        queue_metric="quota_sync_pending_ops",
        pool_inuse_metric="quota_valkey_conns_active",
        pool_max_metric="quota_valkey_conns_max",
        domain_hint="distributed rate-limit and quota service",
        db_peer="quota-valkey-cluster",
        upstream_peer="policy-engine",
    ),
    ServiceProfile(
        name="webhook-relay",
        namespace="integrations",
        cluster="mesh-west-1",
        req_metric="webhook_deliveries_total",
        hist_metric="webhook_attempt_duration_seconds_bucket",
        status_label="code",
        error_values=("500", "502", "504"),
        route_label="event_kind",
        routes=("invoice.created", "member.invited", "export.ready"),
        queue_metric="webhook_retry_queue_depth",
        pool_inuse_metric="webhook_http_conns_used",
        pool_max_metric="webhook_http_conns_cap",
        domain_hint="signed outbound webhook dispatcher",
        db_peer="relay-kafka-broker",
        upstream_peer="hmac-signer",
    ),
    ServiceProfile(
        name="session-vault",
        namespace="security",
        cluster="mesh-east-1",
        req_metric="session_store_ops_total",
        hist_metric="session_op_seconds_bucket",
        status_label="status",
        error_values=("500", "503"),
        route_label="op",
        routes=("create", "rotate", "revoke"),
        queue_metric="session_eviction_backlog",
        pool_inuse_metric="session_pool_inuse_connections",
        pool_max_metric="session_pool_max_connections",
        domain_hint="encrypted session persistence service",
        db_peer="vault-cockroach-db",
        upstream_peer="kms-unwrapper",
    ),
    ServiceProfile(
        name="audit-collector",
        namespace="compliance",
        cluster="mesh-central-1",
        req_metric="audit_events_ingested_total",
        hist_metric="audit_flush_seconds_bucket",
        status_label="status_code",
        error_values=("500", "429"),
        route_label="stream",
        routes=("rbac-changes", "key-access", "admin-writes"),
        queue_metric="audit_buffer_events",
        pool_inuse_metric="audit_writer_pool_busy",
        pool_max_metric="audit_writer_pool_size",
        domain_hint="immutable compliance log collector",
        db_peer="audit-clickhouse",
        upstream_peer="schema-validator",
    ),
    ServiceProfile(
        name="report-builder",
        namespace="analytics",
        cluster="batch-us-2",
        req_metric="report_renders_total",
        hist_metric="report_render_seconds_bucket",
        status_label="outcome",
        error_values=("failed", "oom"),
        route_label="format",
        routes=("csv-export", "pdf-summary", "parquet-dump"),
        queue_metric="report_scheduler_backlog",
        pool_inuse_metric="report_duckdb_slots_inuse",
        pool_max_metric="report_duckdb_slots_max",
        domain_hint="scheduled analytics report generator",
        db_peer="warehouse-replica",
        upstream_peer="chart-rasterizer",
    ),
)

DATASOURCE_SETS = (
    ("prom-main", "loki-main", "tempo-main"),
    ("prometheus-prod", "loki-logs", "tempo-traces"),
    ("metrics-cluster-a", "logs-cluster-a", "traces-cluster-a"),
    ("prom-eu", "loki-eu", "tempo-eu"),
)

ENVIRONMENTS = ("prod", "staging", "canary")
WINDOWS = ("5m", "10m", "15m", "30m", "1h")
QUANTILES = (0.5, 0.9, 0.95, 0.99)
ERROR_BUDGET_SLOS = (0.99, 0.995, 0.999)

INCIDENT_ROOT_CAUSES = (
    {
        "kind": "db_pool_exhaustion",
        "summary": "database connection pool exhaustion caused by slow queries holding connections open",
        "log_level": "error",
        "log_msg": "failed to acquire pooled connection: deadline exceeded waiting for idle slot",
        "log_extra": "wait_ms=4820 pool_state=saturated",
        "span_err": "pool timeout acquiring connection after 5000ms",
        "mitigation": "Raise connection pool limit temporarily, kill long-running blocking queries, and verify index coverage on the hot table.",
    },
    {
        "kind": "oom_killed",
        "summary": "container OOMKilled events during burst traffic triggered repeated pod restarts and 5xx errors",
        "log_level": "fatal",
        "log_msg": "runtime memory limit breached; terminating worker goroutine group",
        "log_extra": "oom_score_adj=997 rss_mb=3980 limit_mb=4096",
        "span_err": "EOF: upstream pod reset connection during restart",
        "mitigation": "Increase container memory limit or reduce batch concurrency, inspect heap profile for retained buffers, and roll back recent memory-heavy release.",
    },
    {
        "kind": "upstream_timeout",
        "summary": "upstream dependency latency spike saturated retry workers and pushed tail latency past timeout",
        "log_level": "error",
        "log_msg": "upstream RPC exceeded deadline; retry budget exhausted",
        "log_extra": "attempt=3 timeout_ms=2500",
        "span_err": "DEADLINE_EXCEEDED calling upstream dependency",
        "mitigation": "Trip circuit breaker or tighten retry backoff, inspect upstream dependency saturation, and isolate degraded route group.",
    },
    {
        "kind": "tls_cert_expiry",
        "summary": "expired or mismatched TLS leaf certificate on upstream handshake rejected client connections",
        "log_level": "error",
        "log_msg": "tls handshake failure: certificate validation failed",
        "log_extra": "reason=certificate_expired rotation_lag_sec=14400",
        "span_err": "x509: certificate has expired or is not yet valid",
        "mitigation": "Force certificate rotation via cert-manager, restart affected proxy pods if cached, and alert 14 days before expiry.",
    },
    {
        "kind": "queue_backpressure",
        "summary": "downstream consumer stall caused unbounded queue backlog and elevated request timeouts",
        "log_level": "warn",
        "log_msg": "queue depth crossed high watermark; rejecting new enqueue requests",
        "log_extra": "backpressure=active drop_policy=shed_oldest",
        "span_err": "queue full: enqueue rejected under backpressure",
        "mitigation": "Scale consumer replicas, inspect poison-pill messages blocking partition offset, and enable adaptive concurrency shedding.",
    },
)


def _make_call_id(rng: random.Random, prefix: str = "call") -> str:
    return f"{prefix}_{rng.getrandbits(48):012x}"


def _assistant_tool_msg(calls: list[tuple[str, str, dict[str, Any]]]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": fn_name,
                    "arguments": json.dumps(args, separators=(",", ":")),
                },
            }
            for call_id, fn_name, args in calls
        ],
    }


def _tool_result_msg(call_id: str, fn_name: str, payload: Any) -> dict[str, Any]:
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "name": fn_name,
        "content": json.dumps(payload, separators=(",", ":")),
    }


def _datasources_payload(prom_uid: str, loki_uid: str, tempo_uid: str) -> list[dict[str, Any]]:
    return [
        {"uid": prom_uid, "name": "Prometheus", "type": "prometheus"},
        {"uid": loki_uid, "name": "Loki", "type": "loki"},
        {"uid": tempo_uid, "name": "Tempo", "type": "tempo"},
    ]


def _rand_ts(rng: random.Random) -> tuple[str, str]:
    base = datetime(2025, 1, 15, 0, 0, 0, tzinfo=timezone.utc) + timedelta(
        days=rng.randint(0, 260),
        hours=rng.randint(0, 23),
        minutes=rng.randint(0, 55),
    )
    end = base + timedelta(minutes=rng.choice([15, 30, 60]))
    return base.strftime("%Y-%m-%dT%H:%M:%SZ"), end.strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_promql(expr: str) -> bool:
    """Validate PromQL syntax with promql_parser if available, else basic check."""
    if not expr or not expr.strip():
        return False
    if promql_parser is not None:
        promql_parser.parse(expr)
        return True
    # Minimal fallback when imported in an environment without promql-parser
    return expr.count("(") == expr.count(")") and expr.count("{") == expr.count("}")


def validate_logql(expr: str) -> bool:
    """Structural sanity check for LogQL expressions."""
    if not expr or "{" not in expr or "}" not in expr:
        return False
    if expr.count("{") != expr.count("}") or expr.count("(") != expr.count(")"):
        return False
    s = expr.strip()
    return bool(re.match(r"^(?:\{|(?:sum|avg|min|max|count|rate|bytes_rate|bytes_over_time|count_over_time|topk|bottomk)\b)", s))


def validate_traceql(expr: str) -> bool:
    """Structural sanity check for TraceQL expressions."""
    if not expr or "{" not in expr or "}" not in expr:
        return False
    return expr.count("{") == expr.count("}") and expr.count("(") == expr.count(")")


def validate_dashboard(dashboard: dict[str, Any]) -> bool:
    """Structural validator for Grafana dashboard JSON (panels, gridPos, targets)."""
    if not isinstance(dashboard, dict):
        raise ValueError("dashboard must be a dict")
    if not dashboard.get("uid") or not dashboard.get("title"):
        raise ValueError("dashboard requires non-empty uid and title")
    panels = dashboard.get("panels")
    if not isinstance(panels, list) or not panels:
        raise ValueError("dashboard requires non-empty panels list")
    occupied: list[tuple[int, int, int, int]] = []
    seen_ids: set[int] = set()
    for p in panels:
        pid = p.get("id")
        if not isinstance(pid, int) or pid in seen_ids:
            raise ValueError(f"invalid or duplicate panel id: {pid}")
        seen_ids.add(pid)
        if not p.get("title") or not p.get("type"):
            raise ValueError(f"panel {pid} missing title or type")
        ds = p.get("datasource")
        if not isinstance(ds, dict) or not ds.get("uid") or not ds.get("type"):
            raise ValueError(f"panel {pid} missing datasource uid/type")
        gp = p.get("gridPos")
        if not isinstance(gp, dict):
            raise ValueError(f"panel {pid} missing gridPos")
        x, y, w, h = gp["x"], gp["y"], gp["w"], gp["h"]
        if not (0 <= x < 24 and w > 0 and x + w <= 24 and h > 0 and y >= 0):
            raise ValueError(f"panel {pid} invalid gridPos: {gp}")
        for ox, oy, ow, oh in occupied:
            overlap_x = x < ox + ow and x + w > ox
            overlap_y = y < oy + oh and y + h > oy
            if overlap_x and overlap_y:
                raise ValueError(f"panel {pid} overlaps existing panel")
        occupied.append((x, y, w, h))
        targets = p.get("targets", [])
        if not isinstance(targets, list) or not targets:
            raise ValueError(f"panel {pid} missing targets")
        for t in targets:
            if not t.get("refId") or not t.get("expr"):
                raise ValueError(f"panel {pid} target missing refId or expr")
            if ds["type"] == "prometheus":
                validate_promql(t["expr"])
            elif ds["type"] == "loki":
                if not validate_logql(t["expr"]):
                    raise ValueError(f"panel {pid} invalid LogQL: {t['expr']}")
    return True


# ---------------------------------------------------------------------------
# Category 1: PromQL discovery -> authoring
# ---------------------------------------------------------------------------

def _gen_promql(idx: int, rng: random.Random) -> dict[str, Any]:
    svc = rng.choice(SYNTH_SERVICES)
    prom_uid, loki_uid, tempo_uid = rng.choice(DATASOURCE_SETS)
    env = rng.choice(ENVIRONMENTS)
    window = rng.choice(WINDOWS)
    route = rng.choice(svc.routes)
    err_code = rng.choice(svc.error_values)
    subkind = rng.choice(
        ["rate_by_status", "histogram_quantile", "error_ratio", "topk_routes", "pool_saturation", "error_budget_burn"]
    )

    c_ds = _make_call_id(rng, "ds")
    c_met = _make_call_id(rng, "met")
    c_lbl = _make_call_id(rng, "lbl")
    c_q = _make_call_id(rng, "prm")

    start_ts, end_ts = _rand_ts(rng)
    metric_list = [svc.req_metric, svc.hist_metric, svc.queue_metric, svc.pool_inuse_metric, svc.pool_max_metric]

    if subkind == "rate_by_status":
        expr = f'sum by ({svc.status_label}) (rate({svc.req_metric}{{service="{svc.name}",env="{env}"}}[{window}]))'
        validate_promql(expr)
        ok_rps = round(rng.uniform(42.0, 480.0), 2)
        err_rps = round(rng.uniform(0.4, 18.5), 2)
        user_q = rng.choice(
            [
                f"What is the per-{svc.status_label} request rate for `{svc.name}` in `{env}` over the last `{window}`?",
                f"Break down `{svc.name}` throughput in `{env}` by {svc.status_label} using a `{window}` rate window.",
                f"Discover the right counter metric for `{svc.name}` and query its `{window}` rate grouped by `{svc.status_label}` in `{env}`.",
            ]
        )
        result = {
            "resultType": "vector",
            "result": [
                {"metric": {svc.status_label: "200"}, "value": [1740000000, str(ok_rps)]},
                {"metric": {svc.status_label: err_code}, "value": [1740000000, str(err_rps)]},
            ],
        }
        answer = (
            f"Using `{svc.req_metric}` on datasource `{prom_uid}`:\n\n"
            f"```promql\n{expr}\n```\n\n"
            f"Observed rates in `{env}` over `{window}`:\n"
            f"- `{svc.status_label}=\"200\"`: **{ok_rps} req/s**\n"
            f"- `{svc.status_label}=\"{err_code}\"`: **{err_rps} req/s**"
        )
        lbl_to_fetch = svc.status_label
        lbl_vals = ["200", *svc.error_values]

    elif subkind == "histogram_quantile":
        q = rng.choice(QUANTILES)
        pct = int(q * 100)
        expr = (
            f'histogram_quantile({q}, sum by (le) '
            f'(rate({svc.hist_metric}{{service="{svc.name}",env="{env}",{svc.route_label}="{route}"}}[{window}])))'
        )
        validate_promql(expr)
        val_s = round(rng.uniform(0.018, 1.85), 4)
        user_q = rng.choice(
            [
                f"Find the p{pct} latency for `{svc.name}` route `{route}` in `{env}` over `{window}`.",
                f"Query Prometheus for `{svc.name}` ({env}) {pct}th percentile duration on `{svc.route_label}={route}` over the last `{window}`.",
            ]
        )
        result = {"resultType": "vector", "result": [{"metric": {}, "value": [1740000000, str(val_s)]}]}
        answer = (
            f"Using histogram bucket metric `{svc.hist_metric}` on `{prom_uid}`:\n\n"
            f"```promql\n{expr}\n```\n\n"
            f"The p{pct} latency for `{svc.name}` (`{svc.route_label}=\"{route}\"`, `{env}`) over `{window}` is **{val_s * 1000:.1f} ms** ({val_s} s)."
        )
        lbl_to_fetch = svc.route_label
        lbl_vals = list(svc.routes)

    elif subkind == "error_ratio":
        err_regex = "|".join(svc.error_values)
        expr = (
            f'(sum(rate({svc.req_metric}{{service="{svc.name}",env="{env}",{svc.status_label}=~"{err_regex}"}}[{window}])) '
            f'/ sum(rate({svc.req_metric}{{service="{svc.name}",env="{env}"}}[{window}]))) * 100'
        )
        validate_promql(expr)
        pct_err = round(rng.uniform(0.12, 9.8), 2)
        user_q = f"Calculate the percentage error rate for `{svc.name}` in `{env}` over `{window}`."
        result = {"resultType": "vector", "result": [{"metric": {}, "value": [1740000000, str(pct_err)]}]}
        answer = (
            f"Computed error percentage on `{prom_uid}` matching error values `{err_regex}`:\n\n"
            f"```promql\n{expr}\n```\n\n"
            f"Current `{window}` error rate for `{svc.name}` in `{env}` is **{pct_err}%**."
        )
        lbl_to_fetch = svc.status_label
        lbl_vals = ["200", *svc.error_values]

    elif subkind == "topk_routes":
        k = rng.choice([2, 3])
        expr = f'topk({k}, sum by ({svc.route_label}) (rate({svc.req_metric}{{service="{svc.name}",env="{env}"}}[{window}])))'
        validate_promql(expr)
        rates = sorted([round(rng.uniform(15.0, 290.0), 2) for _ in range(k)], reverse=True)
        chosen_routes = rng.sample(list(svc.routes), k=min(k, len(svc.routes)))
        user_q = f"Which top {k} `{svc.route_label}` values drive the most traffic on `{svc.name}` in `{env}` over `{window}`?"
        result = {
            "resultType": "vector",
            "result": [
                {"metric": {svc.route_label: r}, "value": [1740000000, str(v)]}
                for r, v in zip(chosen_routes, rates)
            ],
        }
        bullets = "\n".join(f"- `{r}`: **{v} req/s**" for r, v in zip(chosen_routes, rates))
        answer = f"Top {k} `{svc.route_label}` values for `{svc.name}` (`{env}`, `{window}`):\n\n```promql\n{expr}\n```\n\n{bullets}"
        lbl_to_fetch = svc.route_label
        lbl_vals = list(svc.routes)

    elif subkind == "pool_saturation":
        expr = (
            f'(sum({svc.pool_inuse_metric}{{service="{svc.name}",env="{env}"}}) '
            f'/ sum({svc.pool_max_metric}{{service="{svc.name}",env="{env}"}})) * 100'
        )
        validate_promql(expr)
        sat = round(rng.uniform(31.0, 97.5), 1)
        user_q = f"Check the resource/connection pool saturation percentage for `{svc.name}` in `{env}`."
        result = {"resultType": "vector", "result": [{"metric": {}, "value": [1740000000, str(sat)]}]}
        note = " This is critically close to saturation." if sat >= 85 else " Pool headroom is healthy."
        answer = (
            f"Pool utilization for `{svc.name}` (`{env}`) on `{prom_uid}`:\n\n"
            f"```promql\n{expr}\n```\n\n"
            f"Current saturation is **{sat}%**.{note}"
        )
        lbl_to_fetch = "env"
        lbl_vals = list(ENVIRONMENTS)

    else:  # error_budget_burn
        slo = rng.choice(ERROR_BUDGET_SLOS)
        budget = round(1.0 - slo, 4)
        err_regex = "|".join(svc.error_values)
        expr = (
            f'(sum(rate({svc.req_metric}{{service="{svc.name}",env="{env}",{svc.status_label}=~"{err_regex}"}}[{window}])) '
            f'/ clamp_min(sum(rate({svc.req_metric}{{service="{svc.name}",env="{env}"}}[{window}])), 1e-9)) / {budget}'
        )
        validate_promql(expr)
        burn = round(rng.uniform(0.3, 18.4), 2)
        user_q = f"Compute the SLO error-budget burn rate for `{svc.name}` in `{env}` assuming a {slo * 100:.1f}% SLO over `{window}`."
        result = {"resultType": "vector", "result": [{"metric": {}, "value": [1740000000, str(burn)]}]}
        status_txt = "burning fast (alert threshold exceeded)" if burn > 6 else "within normal budget"
        answer = (
            f"Error-budget burn rate for `{svc.name}` ({slo * 100:.1f}% SLO, allowed error ratio `{budget}`):\n\n"
            f"```promql\n{expr}\n```\n\n"
            f"Current `{window}` burn rate is **{burn}x** — {status_txt}."
        )
        lbl_to_fetch = svc.status_label
        lbl_vals = ["200", *svc.error_values]

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_q},
        _assistant_tool_msg([(c_ds, "list_datasources", {"type": "prometheus"})]),
        _tool_result_msg(c_ds, "list_datasources", [_datasources_payload(prom_uid, loki_uid, tempo_uid)[0]]),
        _assistant_tool_msg([(c_met, "list_prometheus_metric_names", {"datasourceUid": prom_uid, "regex": f"{svc.req_metric.split('_')[0]}.*"})]),
        _tool_result_msg(c_met, "list_prometheus_metric_names", metric_list),
        _assistant_tool_msg([(c_lbl, "list_prometheus_label_values", {"datasourceUid": prom_uid, "labelName": lbl_to_fetch})]),
        _tool_result_msg(c_lbl, "list_prometheus_label_values", lbl_vals),
        _assistant_tool_msg([(c_q, "query_prometheus", {"datasourceUid": prom_uid, "expr": expr, "queryType": "instant"})]),
        _tool_result_msg(c_q, "query_prometheus", result),
        {"role": "assistant", "content": answer},
    ]
    return {
        "id": f"synth-promql-{idx:04d}",
        "source": SOURCE_TAG,
        "task_category": "promql_authoring",
        "tools": DEFAULT_MCP_TOOLS,
        "messages": messages,
        "passed": True,
        "metadata": {
            "service": svc.name,
            "env": env,
            "subkind": subkind,
            "promql": expr,
            "window": f"{start_ts}/{end_ts}",
            "synthetic": True,
        },
    }


# ---------------------------------------------------------------------------
# Category 2: Loki discovery -> LogQL
# ---------------------------------------------------------------------------

def _gen_logql(idx: int, rng: random.Random) -> dict[str, Any]:
    svc = rng.choice(SYNTH_SERVICES)
    prom_uid, loki_uid, tempo_uid = rng.choice(DATASOURCE_SETS)
    env = rng.choice(ENVIRONMENTS)
    window = rng.choice(["5m", "10m", "15m", "30m"])
    route = rng.choice(svc.routes)
    subkind = rng.choice(["json_filter", "logfmt_filter", "count_over_time", "error_log_rate", "line_regex"])
    start_ts, end_ts = _rand_ts(rng)

    c_ds = _make_call_id(rng, "ds")
    c_lbl = _make_call_id(rng, "llbl")
    c_q = _make_call_id(rng, "lql")

    available_labels = ["service", "namespace", "env", "cluster", "pod", "level"]

    if subkind == "json_filter":
        logql = f'{{service="{svc.name}", env="{env}"}} | json | level="error" | route="{route}"'
        assert validate_logql(logql)
        count = rng.randint(3, 42)
        user_q = f"Search JSON logs for `{svc.name}` in `{env}` where `level` is `error` and `route` is `{route}`."
        payload = {
            "streams": [
                {
                    "stream": {"service": svc.name, "env": env, "namespace": svc.namespace},
                    "values": [
                        [start_ts, json.dumps({"level": "error", "route": route, "msg": "upstream deadline exceeded", "status": 504})],
                        [end_ts, json.dumps({"level": "error", "route": route, "msg": "connection reset by peer", "status": 502})],
                    ],
                }
            ],
            "matched_count": count,
        }
        answer = (
            f"Queried Loki (`{loki_uid}`) using:\n\n```logql\n{logql}\n```\n\n"
            f"Found **{count}** matching error entries on route `{route}` in `{env}`, including "
            f"`upstream deadline exceeded` (504) and `connection reset by peer` (502)."
        )

    elif subkind == "logfmt_filter":
        min_ms = rng.choice([250, 500, 1000, 1500])
        logql = f'{{service="{svc.name}", namespace="{svc.namespace}"}} | logfmt | duration_ms > {min_ms} | level=~"warn|error"'
        assert validate_logql(logql)
        sample_ms = min_ms + rng.randint(120, 1800)
        user_q = f"Find slow warning/error logfmt entries (over {min_ms}ms) for `{svc.name}` in namespace `{svc.namespace}`."
        payload = {
            "streams": [
                {
                    "stream": {"service": svc.name, "namespace": svc.namespace},
                    "values": [
                        [start_ts, f'level=warn msg="slow handler" duration_ms={sample_ms} peer={svc.db_peer}'],
                    ],
                }
            ],
            "matched_count": rng.randint(2, 19),
        }
        answer = (
            f"Using LogQL logfmt parsing on `{loki_uid}`:\n\n```logql\n{logql}\n```\n\n"
            f"Slowest returned sample took **duration_ms={sample_ms}** while calling `{svc.db_peer}`."
        )

    elif subkind == "count_over_time":
        logql = f'sum by (level) (count_over_time({{service="{svc.name}", env="{env}"}} | json [{window}]))'
        assert validate_logql(logql)
        err_cnt = rng.randint(5, 140)
        warn_cnt = rng.randint(12, 220)
        info_cnt = rng.randint(800, 9500)
        user_q = f"Count `{svc.name}` log lines by `level` in `{env}` over `{window}` using Loki."
        payload = {
            "resultType": "vector",
            "result": [
                {"metric": {"level": "error"}, "value": err_cnt},
                {"metric": {"level": "warn"}, "value": warn_cnt},
                {"metric": {"level": "info"}, "value": info_cnt},
            ],
        }
        answer = (
            f"Log counts by level for `{svc.name}` (`{env}`, `{window}`) via `{loki_uid}`:\n\n"
            f"```logql\n{logql}\n```\n\n"
            f"- `error`: **{err_cnt}**\n- `warn`: **{warn_cnt}**\n- `info`: **{info_cnt}**"
        )

    elif subkind == "error_log_rate":
        logql = f'rate({{service="{svc.name}", env="{env}"}} |= "error" [{window}])'
        assert validate_logql(logql)
        err_rate = round(rng.uniform(0.2, 14.7), 2)
        user_q = f"What is the rate of error log lines per second for `{svc.name}` in `{env}` over `{window}`?"
        payload = {"resultType": "vector", "result": [{"metric": {"service": svc.name}, "value": err_rate}]}
        answer = (
            f"Error log line rate on `{loki_uid}`:\n\n```logql\n{logql}\n```\n\n"
            f"`{svc.name}` (`{env}`) is emitting **{err_rate} error lines/s** over the last `{window}`."
        )

    else:  # line_regex
        code = rng.choice(["timeout", "connection refused", "ECONNRESET", "TLS handshake"])
        logql = f'{{service="{svc.name}", env="{env}"}} |~ "(?i){code}" != "healthcheck"'
        assert validate_logql(logql)
        cnt = rng.randint(1, 28)
        user_q = f"Find logs matching `{code}` (case-insensitive, excluding healthchecks) for `{svc.name}` in `{env}`."
        payload = {
            "streams": [
                {
                    "stream": {"service": svc.name, "env": env},
                    "values": [[start_ts, f"ERROR {code} while communicating with {svc.upstream_peer}"]],
                }
            ],
            "matched_count": cnt,
        }
        answer = (
            f"Executed case-insensitive regex filter on `{loki_uid}`:\n\n```logql\n{logql}\n```\n\n"
            f"Matched **{cnt}** lines referencing `{code}` against `{svc.upstream_peer}` (healthchecks excluded)."
        )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_q},
        _assistant_tool_msg([(c_ds, "list_datasources", {"type": "loki"})]),
        _tool_result_msg(c_ds, "list_datasources", [_datasources_payload(prom_uid, loki_uid, tempo_uid)[1]]),
        _assistant_tool_msg([(c_lbl, "list_loki_label_names", {"datasourceUid": loki_uid})]),
        _tool_result_msg(c_lbl, "list_loki_label_names", available_labels),
        _assistant_tool_msg(
            [
                (
                    c_q,
                    "query_loki_logs",
                    {
                        "datasourceUid": loki_uid,
                        "logql": logql,
                        "startRfc3339": start_ts,
                        "endRfc3339": end_ts,
                        "limit": 20,
                    },
                )
            ]
        ),
        _tool_result_msg(c_q, "query_loki_logs", payload),
        {"role": "assistant", "content": answer},
    ]
    return {
        "id": f"synth-logql-{idx:04d}",
        "source": SOURCE_TAG,
        "task_category": "logql_analysis",
        "tools": DEFAULT_MCP_TOOLS,
        "messages": messages,
        "passed": True,
        "metadata": {"service": svc.name, "env": env, "subkind": subkind, "logql": logql, "synthetic": True},
    }


# ---------------------------------------------------------------------------
# Category 3: Tempo TraceQL + span inspection
# ---------------------------------------------------------------------------

def _gen_traceql(idx: int, rng: random.Random) -> dict[str, Any]:
    svc = rng.choice(SYNTH_SERVICES)
    prom_uid, loki_uid, tempo_uid = rng.choice(DATASOURCE_SETS)
    route = rng.choice(svc.routes)
    dur_ms = rng.choice([300, 500, 800, 1200, 2000])
    trace_id = f"{rng.getrandbits(128):032x}"
    subkind = rng.choice(["error_spans", "slow_spans", "descendant_peer", "combined_error_slow"])

    c_ds = _make_call_id(rng, "ds")
    c_srch = _make_call_id(rng, "tsrc")
    c_get = _make_call_id(rng, "tget")

    observed_ms = dur_ms + rng.randint(150, 2400)
    db_ms = int(observed_ms * rng.uniform(0.72, 0.91))

    if subkind == "error_spans":
        traceql = f'{{resource.service.name="{svc.name}" && status=error}}'
        user_q = f"Find recent error traces for `{svc.name}` and identify the failing span."
        span_status = "ERROR"
        span_msg = f"connection failure calling {svc.db_peer}"
    elif subkind == "slow_spans":
        traceql = f'{{resource.service.name="{svc.name}" && duration > {dur_ms}ms}}'
        user_q = f"Find traces in `{svc.name}` slower than `{dur_ms}ms` and inspect which span dominates latency."
        span_status = "OK"
        span_msg = f"slow query against {svc.db_peer}"
    elif subkind == "descendant_peer":
        traceql = f'{{resource.service.name="{svc.name}"}} >> {{resource.service.name="{svc.upstream_peer}" && status=error}}'
        user_q = f"Locate traces starting in `{svc.name}` that lead to an error span in downstream `{svc.upstream_peer}`."
        span_status = "ERROR"
        span_msg = f"downstream error in {svc.upstream_peer}"
    else:
        traceql = f'{{resource.service.name="{svc.name}" && status=error && duration > {dur_ms}ms}}'
        user_q = f"Search Tempo for `{svc.name}` traces that both errored and exceeded `{dur_ms}ms`, then inspect the slowest failing trace."
        span_status = "ERROR"
        span_msg = f"DEADLINE_EXCEEDED waiting on {svc.db_peer}"

    assert validate_traceql(traceql)

    search_payload = {
        "traces": [
            {
                "traceID": trace_id,
                "rootServiceName": svc.name,
                "rootTraceName": route,
                "durationMs": observed_ms,
                "status": span_status,
            }
        ]
    }
    trace_payload = {
        "traceID": trace_id,
        "spans": [
            {"spanID": "a1b2c3d4", "service": svc.name, "operation": route, "durationMs": observed_ms, "status": span_status},
            {
                "spanID": "e5f6a7b8",
                "parentSpanID": "a1b2c3d4",
                "service": svc.db_peer if subkind != "descendant_peer" else svc.upstream_peer,
                "operation": "execute",
                "durationMs": db_ms,
                "status": span_status,
                "statusMessage": span_msg,
            },
        ],
    }
    share = round((db_ms / observed_ms) * 100, 1)
    callee = svc.db_peer if subkind != "descendant_peer" else svc.upstream_peer
    answer = (
        f"Searched Tempo (`{tempo_uid}`) with:\n\n```traceql\n{traceql}\n```\n\n"
        f"Inspected trace `{trace_id}` (`{route}`, total **{observed_ms} ms**, status `{span_status}`):\n"
        f"- Child span `e5f6a7b8` in `{callee}` consumed **{db_ms} ms** (**{share}%** of total trace time).\n"
        f"- Span message: `{span_msg}`."
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_q},
        _assistant_tool_msg([(c_ds, "list_datasources", {"type": "tempo"})]),
        _tool_result_msg(c_ds, "list_datasources", [_datasources_payload(prom_uid, loki_uid, tempo_uid)[2]]),
        _assistant_tool_msg([(c_srch, "search_traces", {"datasourceUid": tempo_uid, "query": traceql, "limit": 10})]),
        _tool_result_msg(c_srch, "search_traces", search_payload),
        _assistant_tool_msg([(c_get, "get_trace", {"datasourceUid": tempo_uid, "traceId": trace_id})]),
        _tool_result_msg(c_get, "get_trace", trace_payload),
        {"role": "assistant", "content": answer},
    ]
    return {
        "id": f"synth-traceql-{idx:04d}",
        "source": SOURCE_TAG,
        "task_category": "traceql_tracing",
        "tools": DEFAULT_MCP_TOOLS,
        "messages": messages,
        "passed": True,
        "metadata": {"service": svc.name, "subkind": subkind, "traceql": traceql, "trace_id": trace_id, "synthetic": True},
    }


# ---------------------------------------------------------------------------
# Category 4: Grafana dashboard JSON creation & panel fixes
# ---------------------------------------------------------------------------

def _gen_dashboard(idx: int, rng: random.Random) -> dict[str, Any]:
    svc = rng.choice(SYNTH_SERVICES)
    prom_uid, loki_uid, tempo_uid = rng.choice(DATASOURCE_SETS)
    env = rng.choice(ENVIRONMENTS)
    uid = f"dash-{svc.name}-{rng.randint(100, 999)}"
    mode = rng.choice(["create_red", "fix_broken_panel", "fix_overlap_and_unit"])

    c_ds = _make_call_id(rng, "ds")
    c_upd = _make_call_id(rng, "dupd")

    err_regex = "|".join(svc.error_values)
    rate_expr = f'sum(rate({svc.req_metric}{{service="{svc.name}",env="{env}"}}[5m]))'
    err_expr = (
        f'(sum(rate({svc.req_metric}{{service="{svc.name}",env="{env}",{svc.status_label}=~"{err_regex}"}}[5m])) '
        f'/ sum(rate({svc.req_metric}{{service="{svc.name}",env="{env}"}}[5m]))) * 100'
    )
    lat_expr = (
        f'histogram_quantile(0.99, sum by (le) '
        f'(rate({svc.hist_metric}{{service="{svc.name}",env="{env}"}}[5m])))'
    )
    log_expr = f'{{service="{svc.name}", env="{env}"}} |= "error"'

    validate_promql(rate_expr)
    validate_promql(err_expr)
    validate_promql(lat_expr)
    assert validate_logql(log_expr)

    good_dashboard = {
        "uid": uid,
        "title": f"{svc.name} ({env}) RED Dashboard",
        "schemaVersion": 39,
        "tags": ["synthetic", svc.namespace, env],
        "panels": [
            {
                "id": 1,
                "title": "Request Rate",
                "type": "timeseries",
                "datasource": {"type": "prometheus", "uid": prom_uid},
                "gridPos": {"x": 0, "y": 0, "w": 12, "h": 8},
                "fieldConfig": {"defaults": {"unit": "reqps"}},
                "targets": [{"refId": "A", "expr": rate_expr}],
            },
            {
                "id": 2,
                "title": "Error Rate (%)",
                "type": "timeseries",
                "datasource": {"type": "prometheus", "uid": prom_uid},
                "gridPos": {"x": 12, "y": 0, "w": 12, "h": 8},
                "fieldConfig": {
                    "defaults": {
                        "unit": "percent",
                        "thresholds": {
                            "mode": "absolute",
                            "steps": [
                                {"color": "green", "value": None},
                                {"color": "yellow", "value": 1},
                                {"color": "red", "value": 5},
                            ],
                        },
                    }
                },
                "targets": [{"refId": "A", "expr": err_expr}],
            },
            {
                "id": 3,
                "title": "p99 Latency",
                "type": "timeseries",
                "datasource": {"type": "prometheus", "uid": prom_uid},
                "gridPos": {"x": 0, "y": 8, "w": 12, "h": 8},
                "fieldConfig": {"defaults": {"unit": "s"}},
                "targets": [{"refId": "A", "expr": lat_expr}],
            },
            {
                "id": 4,
                "title": "Recent Error Logs",
                "type": "logs",
                "datasource": {"type": "loki", "uid": loki_uid},
                "gridPos": {"x": 12, "y": 8, "w": 12, "h": 8},
                "targets": [{"refId": "A", "expr": log_expr}],
            },
        ],
    }
    validate_dashboard(good_dashboard)

    if mode == "create_red":
        user_q = (
            f"Create a Grafana RED dashboard (uid `{uid}`) for `{svc.name}` in `{env}` with "
            f"Request Rate, Error Rate % (with thresholds), p99 Latency, and Error Logs panels."
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_q},
            _assistant_tool_msg([(c_ds, "list_datasources", {})]),
            _tool_result_msg(c_ds, "list_datasources", _datasources_payload(prom_uid, loki_uid, tempo_uid)),
            _assistant_tool_msg(
                [
                    (
                        c_upd,
                        "update_dashboard",
                        {
                            "dashboard": good_dashboard,
                            "message": f"Create RED dashboard for {svc.name} ({env})",
                            "overwrite": True,
                        },
                    )
                ]
            ),
            _tool_result_msg(c_upd, "update_dashboard", {"status": "success", "uid": uid, "version": 1}),
            {
                "role": "assistant",
                "content": (
                    f"Created dashboard `{uid}` (**{good_dashboard['title']}**, version 1) with 4 non-overlapping panels "
                    f"backed by `{prom_uid}` (Request Rate `reqps`, Error Rate `percent` with 1%/5% thresholds, p99 Latency `s`) "
                    f"and `{loki_uid}` (Recent Error Logs)."
                ),
            },
        ]
    else:
        c_get = _make_call_id(rng, "dget")
        broken_dash = json.loads(json.dumps(good_dashboard))
        if mode == "fix_broken_panel":
            broken_dash["panels"][2]["targets"][0]["expr"] = f'histogram_quantile(0.99, rate({svc.hist_metric}[5m]))'
            broken_dash["panels"][2]["datasource"]["uid"] = "dead-prom-uid"
            user_q = f"Dashboard `{uid}` has a broken p99 Latency panel (wrong datasource UID and missing `sum by (le)`). Fetch it, fix it, and save."
            fix_note = f"Fixed panel 3 datasource UID from `dead-prom-uid` to `{prom_uid}` and added `sum by (le)` plus `service`/`env` label filters."
        else:
            broken_dash["panels"][1]["gridPos"] = {"x": 6, "y": 0, "w": 12, "h": 8}
            broken_dash["panels"][1]["fieldConfig"]["defaults"]["unit"] = "short"
            user_q = f"Panel 2 (Error Rate) on dashboard `{uid}` overlaps Panel 1 and uses unit `short` instead of `percent`. Fix and update the dashboard."
            fix_note = "Moved Panel 2 to `x=12, y=0, w=12, h=8` (eliminating overlap with Panel 1) and changed unit from `short` to `percent`."

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_q},
            _assistant_tool_msg([(c_ds, "list_datasources", {}), (c_get, "get_dashboard_by_uid", {"uid": uid})]),
            _tool_result_msg(c_ds, "list_datasources", _datasources_payload(prom_uid, loki_uid, tempo_uid)),
            _tool_result_msg(c_get, "get_dashboard_by_uid", broken_dash),
            _assistant_tool_msg(
                [
                    (
                        c_upd,
                        "update_dashboard",
                        {"dashboard": good_dashboard, "message": fix_note, "overwrite": True},
                    )
                ]
            ),
            _tool_result_msg(c_upd, "update_dashboard", {"status": "success", "uid": uid, "version": 2}),
            {
                "role": "assistant",
                "content": f"Updated dashboard `{uid}` to **version 2**. {fix_note}",
            },
        ]

    return {
        "id": f"synth-dash-{idx:04d}",
        "source": SOURCE_TAG,
        "task_category": "dashboard_authoring",
        "tools": DEFAULT_MCP_TOOLS,
        "messages": messages,
        "passed": True,
        "metadata": {"service": svc.name, "env": env, "dashboard_uid": uid, "mode": mode, "synthetic": True},
    }


# ---------------------------------------------------------------------------
# Category 5: Multi-signal incident root-cause triage
# ---------------------------------------------------------------------------

def _gen_incident_rca(idx: int, rng: random.Random) -> dict[str, Any]:
    svc = rng.choice(SYNTH_SERVICES)
    prom_uid, loki_uid, tempo_uid = rng.choice(DATASOURCE_SETS)
    env = rng.choice(["prod", "canary"])
    rc = rng.choice(INCIDENT_ROOT_CAUSES)
    start_ts, end_ts = _rand_ts(rng)
    trace_id = f"{rng.getrandbits(128):032x}"
    err_pct = round(rng.uniform(7.5, 42.0), 1)
    p99_s = round(rng.uniform(1.4, 5.8), 2)
    err_regex = "|".join(svc.error_values)

    prom_err_expr = (
        f'(sum(rate({svc.req_metric}{{service="{svc.name}",env="{env}",{svc.status_label}=~"{err_regex}"}}[5m])) '
        f'/ sum(rate({svc.req_metric}{{service="{svc.name}",env="{env}"}}[5m]))) * 100'
    )
    prom_lat_expr = f'histogram_quantile(0.99, sum by (le) (rate({svc.hist_metric}{{service="{svc.name}",env="{env}"}}[5m])))'
    logql = f'{{service="{svc.name}", env="{env}"}} |= "{rc["log_level"]}"'
    traceql = f'{{resource.service.name="{svc.name}" && status=error}}'

    validate_promql(prom_err_expr)
    validate_promql(prom_lat_expr)
    assert validate_logql(logql)
    assert validate_traceql(traceql)

    c_al = _make_call_id(rng, "alr")
    c_pe = _make_call_id(rng, "prme")
    c_pl = _make_call_id(rng, "prml")
    c_lg = _make_call_id(rng, "lgi")
    c_tr = _make_call_id(rng, "trc")
    c_gt = _make_call_id(rng, "gtr")

    user_q = (
        f"On-call alert fired for `{svc.name}` in `{env}` between {start_ts} and {end_ts}. "
        f"Correlate alerts, metrics, logs, and traces to produce a grounded root-cause analysis."
    )
    span_ms = int(p99_s * 1000)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_q},
        _assistant_tool_msg(
            [
                (c_al, "list_alert_rules", {}),
                (c_pe, "query_prometheus", {"datasourceUid": prom_uid, "expr": prom_err_expr, "queryType": "instant"}),
                (c_pl, "query_prometheus", {"datasourceUid": prom_uid, "expr": prom_lat_expr, "queryType": "instant"}),
            ]
        ),
        _tool_result_msg(
            c_al,
            "list_alert_rules",
            [{"title": f"{svc.name}-high-error-rate", "state": "firing", "env": env}],
        ),
        _tool_result_msg(
            c_pe,
            "query_prometheus",
            {"resultType": "vector", "result": [{"metric": {}, "value": [1740000000, str(err_pct)]}]},
        ),
        _tool_result_msg(
            c_pl,
            "query_prometheus",
            {"resultType": "vector", "result": [{"metric": {}, "value": [1740000000, str(p99_s)]}]},
        ),
        _assistant_tool_msg(
            [
                (
                    c_lg,
                    "query_loki_logs",
                    {
                        "datasourceUid": loki_uid,
                        "logql": logql,
                        "startRfc3339": start_ts,
                        "endRfc3339": end_ts,
                        "limit": 10,
                    },
                ),
                (c_tr, "search_traces", {"datasourceUid": tempo_uid, "query": traceql, "limit": 5}),
            ]
        ),
        _tool_result_msg(
            c_lg,
            "query_loki_logs",
            {
                "streams": [
                    {
                        "stream": {"service": svc.name, "env": env, "level": rc["log_level"]},
                        "values": [[start_ts, f'{rc["log_msg"]} ({rc["log_extra"]}) peer={svc.db_peer}']],
                    }
                ]
            },
        ),
        _tool_result_msg(
            c_tr,
            "search_traces",
            {"traces": [{"traceID": trace_id, "rootServiceName": svc.name, "durationMs": span_ms, "status": "ERROR"}]},
        ),
        _assistant_tool_msg([(c_gt, "get_trace", {"datasourceUid": tempo_uid, "traceId": trace_id})]),
        _tool_result_msg(
            c_gt,
            "get_trace",
            {
                "traceID": trace_id,
                "spans": [
                    {"spanID": "root01", "service": svc.name, "durationMs": span_ms, "status": "ERROR"},
                    {
                        "spanID": "leaf02",
                        "parentSpanID": "root01",
                        "service": svc.db_peer,
                        "durationMs": int(span_ms * 0.88),
                        "status": "ERROR",
                        "statusMessage": rc["span_err"],
                    },
                ],
            },
        ),
        {
            "role": "assistant",
            "content": (
                f"### Root Cause Summary — `{svc.name}` (`{env}`)\n"
                f"- **Alert**: `{svc.name}-high-error-rate` is `firing`.\n"
                f"- **Metrics (`{prom_uid}`)**: Error rate reached **{err_pct}%** and p99 latency climbed to **{p99_s} s** ({span_ms} ms).\n"
                f"- **Logs (`{loki_uid}`)**: `{rc['log_level']}` entries report: `{rc['log_msg']}` ({rc['log_extra']}) targeting `{svc.db_peer}`.\n"
                f"- **Traces (`{tempo_uid}`)**: Error trace `{trace_id}` spends **{int(span_ms * 0.88)} ms** in child span `leaf02` (`{svc.db_peer}`) failing with `{rc['span_err']}`.\n"
                f"- **Root cause**: {rc['summary']}.\n"
                f"- **Recommended mitigation**: {rc['mitigation']}"
            ),
        },
    ]
    return {
        "id": f"synth-rca-{idx:04d}",
        "source": SOURCE_TAG,
        "task_category": "incident_rca",
        "tools": DEFAULT_MCP_TOOLS,
        "messages": messages,
        "passed": True,
        "metadata": {"service": svc.name, "env": env, "root_cause": rc["kind"], "trace_id": trace_id, "synthetic": True},
    }


# ---------------------------------------------------------------------------
# Category 6: Tool-error recovery trajectories
# ---------------------------------------------------------------------------

def _gen_error_recovery(idx: int, rng: random.Random) -> dict[str, Any]:
    svc = rng.choice(SYNTH_SERVICES)
    prom_uid, loki_uid, tempo_uid = rng.choice(DATASOURCE_SETS)
    env = rng.choice(ENVIRONMENTS)
    window = rng.choice(["5m", "15m", "30m"])
    mode = rng.choice(["promql_syntax_error", "unknown_metric_name", "loki_missing_label", "traceql_bad_syntax"])

    if mode == "promql_syntax_error":
        bad_expr = f'sum rate({svc.req_metric}{{service="{svc.name}",env="{env}"}}[{window}])'
        good_expr = f'sum(rate({svc.req_metric}{{service="{svc.name}",env="{env}"}}[{window}]))'
        validate_promql(good_expr)
        val = round(rng.uniform(18.0, 260.0), 2)
        c1, c2 = _make_call_id(rng, "bad"), _make_call_id(rng, "fix")
        user_q = f"Get total request rate for `{svc.name}` in `{env}` over `{window}`."
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_q},
            _assistant_tool_msg([(c1, "query_prometheus", {"datasourceUid": prom_uid, "expr": bad_expr, "queryType": "instant"})]),
            _tool_result_msg(
                c1,
                "query_prometheus",
                {"error": "bad_data: parse error: unexpected identifier \"rate\" after aggregation operator \"sum\"; missing '('"},
            ),
            _assistant_tool_msg([(c2, "query_prometheus", {"datasourceUid": prom_uid, "expr": good_expr, "queryType": "instant"})]),
            _tool_result_msg(
                c2,
                "query_prometheus",
                {"resultType": "vector", "result": [{"metric": {}, "value": [1740000000, str(val)]}]},
            ),
            {
                "role": "assistant",
                "content": (
                    f"The first query failed with a PromQL parse error (missing parentheses around `rate(...)` inside `sum(...)`). "
                    f"Retried with:\n\n```promql\n{good_expr}\n```\n\n"
                    f"Total `{window}` request rate for `{svc.name}` in `{env}` is **{val} req/s**."
                ),
            },
        ]

    elif mode == "unknown_metric_name":
        wrong_metric = f"{svc.name.replace('-', '_')}_http_reqs_total"
        good_expr = f'sum by ({svc.status_label}) (rate({svc.req_metric}{{service="{svc.name}",env="{env}"}}[{window}]))'
        validate_promql(good_expr)
        ok_v = round(rng.uniform(25.0, 310.0), 2)
        err_v = round(rng.uniform(0.2, 6.4), 2)
        c1, c2, c3 = _make_call_id(rng, "bad"), _make_call_id(rng, "disc"), _make_call_id(rng, "fix")
        user_q = f"Check the request rate by status for `{svc.name}` in `{env}` over `{window}`."
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_q},
            _assistant_tool_msg(
                [(c1, "query_prometheus", {"datasourceUid": prom_uid, "expr": f'rate({wrong_metric}{{env="{env}"}}[{window}])'})]
            ),
            _tool_result_msg(
                c1,
                "query_prometheus",
                {"error": f"metric '{wrong_metric}' not found; use list_prometheus_metric_names to discover valid metrics"},
            ),
            _assistant_tool_msg(
                [(c2, "list_prometheus_metric_names", {"datasourceUid": prom_uid, "regex": f"{svc.req_metric.split('_')[0]}.*"})]
            ),
            _tool_result_msg(c2, "list_prometheus_metric_names", [svc.req_metric, svc.hist_metric, svc.queue_metric]),
            _assistant_tool_msg([(c3, "query_prometheus", {"datasourceUid": prom_uid, "expr": good_expr, "queryType": "instant"})]),
            _tool_result_msg(
                c3,
                "query_prometheus",
                {
                    "resultType": "vector",
                    "result": [
                        {"metric": {svc.status_label: "200"}, "value": [1740000000, str(ok_v)]},
                        {"metric": {svc.status_label: svc.error_values[0]}, "value": [1740000000, str(err_v)]},
                    ],
                },
            ),
            {
                "role": "assistant",
                "content": (
                    f"`{wrong_metric}` did not exist. After discovering `{svc.req_metric}` via `list_prometheus_metric_names`, "
                    f"I queried:\n\n```promql\n{good_expr}\n```\n\n"
                    f"Results (`{env}`, `{window}`): `200` = **{ok_v} req/s**, `{svc.error_values[0]}` = **{err_v} req/s**."
                ),
            },
        ]

    elif mode == "loki_missing_label":
        bad_logql = f'{{app="{svc.name}"}} |= "error"'
        good_logql = f'{{service="{svc.name}", env="{env}"}} |= "error"'
        assert validate_logql(good_logql)
        c1, c2, c3 = _make_call_id(rng, "bad"), _make_call_id(rng, "disc"), _make_call_id(rng, "fix")
        cnt = rng.randint(2, 31)
        user_q = f"Fetch error logs for `{svc.name}` in `{env}`."
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_q},
            _assistant_tool_msg([(c1, "query_loki_logs", {"datasourceUid": loki_uid, "logql": bad_logql, "limit": 10})]),
            _tool_result_msg(c1, "query_loki_logs", {"streams": [], "warning": "0 streams matched selector; label 'app' may not exist"}),
            _assistant_tool_msg([(c2, "list_loki_label_names", {"datasourceUid": loki_uid})]),
            _tool_result_msg(c2, "list_loki_label_names", ["service", "namespace", "env", "pod", "level"]),
            _assistant_tool_msg([(c3, "query_loki_logs", {"datasourceUid": loki_uid, "logql": good_logql, "limit": 10})]),
            _tool_result_msg(
                c3,
                "query_loki_logs",
                {
                    "streams": [
                        {
                            "stream": {"service": svc.name, "env": env},
                            "values": [["2025-05-01T12:00:00Z", f"error connecting to {svc.db_peer}"]],
                        }
                    ],
                    "matched_count": cnt,
                },
            ),
            {
                "role": "assistant",
                "content": (
                    f"Using label `app` returned 0 streams. `list_loki_label_names` showed the correct stream label is `service`. "
                    f"Re-ran `{good_logql}` and found **{cnt}** error lines mentioning `{svc.db_peer}`."
                ),
            },
        ]

    else:  # traceql_bad_syntax
        bad_tql = f'service.name="{svc.name}" status=error'
        good_tql = f'{{resource.service.name="{svc.name}" && status=error}}'
        assert validate_traceql(good_tql)
        trace_id = f"{rng.getrandbits(128):032x}"
        dur = rng.randint(420, 2900)
        c1, c2 = _make_call_id(rng, "bad"), _make_call_id(rng, "fix")
        user_q = f"Search Tempo for failing traces on `{svc.name}`."
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_q},
            _assistant_tool_msg([(c1, "search_traces", {"datasourceUid": tempo_uid, "query": bad_tql, "limit": 5})]),
            _tool_result_msg(
                c1,
                "search_traces",
                {"error": "invalid TraceQL: spanset conditions must be wrapped in '{ ... }' and joined with '&&'"},
            ),
            _assistant_tool_msg([(c2, "search_traces", {"datasourceUid": tempo_uid, "query": good_tql, "limit": 5})]),
            _tool_result_msg(
                c2,
                "search_traces",
                {"traces": [{"traceID": trace_id, "rootServiceName": svc.name, "durationMs": dur, "status": "ERROR"}]},
            ),
            {
                "role": "assistant",
                "content": (
                    f"Fixed the TraceQL spanset syntax (`{{... && ...}}` with `resource.service.name`) and retried:\n\n"
                    f"```traceql\n{good_tql}\n```\n\n"
                    f"Found error trace `{trace_id}` with duration **{dur} ms**."
                ),
            },
        ]

    return {
        "id": f"synth-recovery-{idx:04d}",
        "source": SOURCE_TAG,
        "task_category": "error_recovery",
        "tools": DEFAULT_MCP_TOOLS,
        "messages": messages,
        "passed": True,
        "metadata": {"service": svc.name, "env": env, "mode": mode, "synthetic": True},
    }


GENERATORS: dict[str, Callable[[int, random.Random], dict[str, Any]]] = {
    "promql_authoring": _gen_promql,
    "logql_analysis": _gen_logql,
    "traceql_tracing": _gen_traceql,
    "dashboard_authoring": _gen_dashboard,
    "incident_rca": _gen_incident_rca,
    "error_recovery": _gen_error_recovery,
}


def check_no_leakage(
    record: dict[str, Any],
    forbidden_terms: set[str] | frozenset[str] = FORBIDDEN_EVAL_SERVICES,
) -> None:
    """Assert a synthetic record contains no forbidden eval service/task terms."""
    blob = json.dumps(record).lower()
    for term in forbidden_terms:
        pat = rf"(?<![a-z0-9_-]){re.escape(term.lower())}(?![a-z0-9_-])"
        if re.search(pat, blob):
            raise ValueError(f"Leakage detected: forbidden eval term '{term}' found in record {record.get('id')}")


def generate_dataset(
    count: int = 720,
    seed: int = 42,
    extra_forbidden_terms: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Generate `count` verified, balanced synthetic trajectories across all 6 categories."""
    if count < len(CATEGORIES):
        raise ValueError(f"count must be >= {len(CATEGORIES)}")

    rng = random.Random(seed)
    forbidden = set(FORBIDDEN_EVAL_SERVICES)
    if extra_forbidden_terms:
        forbidden.update(t.strip().lower() for t in extra_forbidden_terms if t.strip())

    records: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    per_cat = count // len(CATEGORIES)
    remainder = count % len(CATEGORIES)

    for cat_i, cat in enumerate(CATEGORIES):
        target = per_cat + (1 if cat_i < remainder else 0)
        gen = GENERATORS[cat]
        produced = 0
        attempts = 0
        while produced < target:
            attempts += 1
            if attempts > target * 20:
                raise RuntimeError(f"Could not generate {target} unique records for {cat}")
            rec = gen(produced, rng)
            # Hash messages without ephemeral call IDs/timestamps for semantic diversity
            fingerprint_src = json.dumps(
                [m["content"] for m in rec["messages"] if m["role"] in ("user", "assistant")],
                sort_keys=True,
            )
            h = hashlib.sha256(fingerprint_src.encode("utf-8")).hexdigest()
            if h in seen_hashes:
                continue
            check_no_leakage(rec, forbidden)
            seen_hashes.add(h)
            records.append(rec)
            produced += 1

    rng.shuffle(records)
    return records


def write_jsonl(records: list[dict[str, Any]], output_path: Path) -> dict[str, Any]:
    """Write records to JSONL and return dataset summary stats."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
    cat_counts = Counter(r["task_category"] for r in records)
    total_msgs = sum(len(r["messages"]) for r in records)
    return {
        "output": str(output_path),
        "total_records": len(records),
        "total_messages": total_msgs,
        "avg_messages_per_record": round(total_msgs / max(1, len(records)), 2),
        "category_counts": dict(sorted(cat_counts.items())),
        "promql_parser_enabled": promql_parser is not None,
        "source": SOURCE_TAG,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate clean synthetic Grafana MCP trajectories.")
    parser.add_argument("--output", type=Path, default=Path("data/synth_o11y/trajectories.jsonl"))
    parser.add_argument("--count", type=int, default=720)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--forbidden-terms",
        type=str,
        default="",
        help="Comma-separated additional eval service/metric terms to forbid.",
    )
    args = parser.parse_args(argv)
    extra = {t.strip() for t in args.forbidden_terms.split(",") if t.strip()}
    records = generate_dataset(count=args.count, seed=args.seed, extra_forbidden_terms=extra)
    stats = write_jsonl(records, args.output)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
