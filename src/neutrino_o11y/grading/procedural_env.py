"""Seed-reproducible procedural observability RL/RFT+DPO environment.

Generates 300 strictly uncontaminated tasks (5 categories x 60 tasks) across
fresh synthetic microservice domains:
  1. dashboard_extend  — extend existing Grafana dashboards without clobbering
  2. logql_aggregate   — exact LogQL metric aggregations, |~, !=, parser order, __error__=""
  3. tempo_trace_ms    — full 32-hex traceID + OTLP UnixNano -> ms conversion
  4. multi_signal_rca  — Prometheus + Loki + Tempo + deploy-event triage
  5. promql_query      — histogram_quantile(by (le)), error ratios, gauge aggs (no rate!), topk/burn

Every generated task passes the automated anti-contamination guard against
both local eval terms (`FORBIDDEN_EVAL_SERVICES`) and `grafana/o11y-bench`
phrases (`o11y_bench_blocklist.json`).
"""

from __future__ import annotations

import copy
import json
import math
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from neutrino_o11y.grading.dashboard_checks import find_grid_overlaps
from neutrino_o11y.grading.logql_traceql_checks import parse_logql, parse_traceql
from neutrino_o11y.grading.promql_checks import validate_promql_syntax
from neutrino_o11y.training.real_world_data import is_contaminated, load_o11y_bench_phrases
from neutrino_o11y.training.synth_data import FORBIDDEN_EVAL_SERVICES

# --- Fresh synthetic domain vocabulary (100% disjoint from eval & o11y-bench) ---

PROCEDURAL_SERVICES: tuple[str, ...] = (
    "cobalt-gateway",
    "amber-ledger",
    "spruce-indexer",
    "quartz-ingest",
    "cedar-router",
    "topaz-worker",
    "birch-catalog",
    "flint-search",
    "opal-notifier",
    "onyx-scheduler",
    "slate-profiler",
    "jade-dispatcher",
    "garnet-relay",
    "basalt-archiver",
    "ivory-tokenizer",
    "cypress-proxy",
)

# Extra hard-guard terms from o11y-bench service names (belt-and-suspenders)
_EXTRA_FORBIDDEN_TERMS: frozenset[str] = frozenset(
    {
        "user-service",
        "order-service",
        "payment-service",
        "webapp",
        "api-gateway",
        "checkout",
        "payments",
        "inventory",
        "service-overview",
        "auth-cache-refresh",
        "retry-backlog",
        "cache-refresh",
    }
)

ALL_PROCEDURAL_CATEGORIES: tuple[str, ...] = (
    "dashboard_extend",
    "logql_aggregate",
    "tempo_trace_ms",
    "multi_signal_rca",
    "promql_query",
)

_PROM_DS_UID = "prom-telemetry"
_LOKI_DS_UID = "loki-telemetry"
_TEMPO_DS_UID = "tempo-telemetry"

_BASE_EPOCH_S = 1796000000  # 2026-11-30T00:53:20Z (disjoint from eval window)
_BASE_EPOCH_NS = _BASE_EPOCH_S * 1_000_000_000

_DEFAULT_BLOCKLIST_PATH = Path("data/real_world_o11y/o11y_bench_blocklist.json")

_PROM_METRICS_POOL: tuple[dict[str, str], ...] = (
    {"name": "ingest_lag_seconds", "title": "Ingest Lag", "unit": "s", "type": "gauge"},
    {"name": "queue_depth_items", "title": "Queue Depth", "unit": "short", "type": "gauge"},
    {"name": "spool_wait_seconds", "title": "Spool Wait", "unit": "s", "type": "gauge"},
    {"name": "worker_batch_seconds", "title": "Worker Batch Duration", "unit": "s", "type": "gauge"},
    {"name": "rpc_calls_total", "title": "RPC Throughput", "unit": "reqps", "type": "counter"},
    {"name": "dispatch_errors_total", "title": "Dispatch Errors", "unit": "reqps", "type": "counter"},
    {"name": "frame_sync_delay_seconds", "title": "Frame Sync Delay", "unit": "s", "type": "gauge"},
    {"name": "buffer_fill_ratio", "title": "Buffer Fill Ratio", "unit": "percentunit", "type": "gauge"},
)

_LOG_FIELDS_POOL: tuple[dict[str, str], ...] = (
    {"field": "lag_ms", "event": "batch-sync", "label": "sync lag"},
    {"field": "duration_ms", "event": "frame-encode", "label": "encode duration"},
    {"field": "wait_ms", "event": "spool-flush", "label": "spool wait"},
    {"field": "depth_items", "event": "shard-drain", "label": "shard queue depth"},
    {"field": "retries", "event": "relay-push", "label": "relay retries"},
)

_SPAN_OPS_POOL: tuple[tuple[str, str], ...] = (
    ("POST /v2/ingest", "ingest.write_batch"),
    ("POST /v2/dispatch", "dispatch.enqueue"),
    ("GET /v2/index", "index.lookup_shard"),
    ("POST /v2/ledger", "ledger.commit_entry"),
    ("GET /v2/search", "search.rank_docs"),
    ("POST /v2/notify", "notify.send_fanout"),
)


# --- Dataclasses ---

@dataclass
class GradeResult:
    """Outcome of deterministic procedural task grading."""

    passed: bool
    score: float
    failed_checks: list[str] = field(default_factory=list)


@dataclass
class ToolInvocation:
    """Recorded tool call inside a MockSession."""

    name: str
    arguments: dict[str, Any]
    result_text: str
    is_error: bool = False


class MockSession:
    """Stateful per-episode mock Grafana MCP session."""

    def __init__(self, handler: Callable[[str, dict[str, Any], "MockSession"], tuple[dict[str, Any], bool]]) -> None:
        self._handler = handler
        self.history: list[ToolInvocation] = []
        self.state: dict[str, Any] = {}

    def call_tool(self, name: str, args: dict[str, Any] | None = None) -> str:
        parsed_args = dict(args or {})
        try:
            payload, is_err = self._handler(name, parsed_args, self)
        except Exception as exc:
            payload, is_err = {"isError": True, "error": str(exc)}, True
        text = json.dumps(payload, ensure_ascii=False)
        self.history.append(
            ToolInvocation(
                name=name,
                arguments=parsed_args,
                result_text=text,
                is_error=is_err or bool(payload.get("isError")),
            )
        )
        return text


@dataclass
class ProceduralTask:
    """Self-contained procedural observability task with grader and oracle."""

    task_id: str
    category: str
    prompt: str
    openai_tools: list[dict[str, Any]]
    _session_factory: Callable[[], MockSession]
    _grader: Callable[[list[dict[str, Any]], MockSession], GradeResult]
    _oracle_builder: Callable[[], list[dict[str, Any]]]
    metadata: dict[str, Any] = field(default_factory=dict)

    def reset(self) -> MockSession:
        return self._session_factory()

    def grade(self, transcript_messages: list[dict[str, Any]], session: MockSession) -> GradeResult:
        return self._grader(transcript_messages, session)

    def oracle_trajectory(self) -> list[dict[str, Any]]:
        return self._oracle_builder()


# --- Shared Helpers ---

def _extract_final_assistant_text(messages: list[dict[str, Any]]) -> str:
    """Extract final assistant text (ignoring tool-calling planning turns)."""
    last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    for i in range(len(messages) - 1, last_user, -1):
        m = messages[i]
        if m.get("role") != "assistant":
            continue
        if m.get("tool_calls"):
            return ""
        content = str(m.get("content") or "").strip()
        if content:
            return content
    return ""


def _parse_numbers_with_units(text: str) -> list[tuple[float, str]]:
    """Extract (value, lowercase_unit) pairs, stripping 32-hex trace IDs first."""
    cleaned = re.sub(r"\b[0-9a-fA-F]{16,32}\b", " ", text or "")
    out: list[tuple[float, str]] = []
    for m in re.finditer(
        r"(?<![a-zA-Z0-9_.-])(-?\d{1,3}(?:,\d{3})+|-?\d+(?:\.\d+)?)\s*(%|ms|µs|us|ns|seconds?|secs?|s|items?|req/s|rps)?(?![a-zA-Z0-9_])",
        cleaned,
        re.IGNORECASE,
    ):
        try:
            v = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        out.append((v, (m.group(2) or "").lower()))
    return out


def _has_ms_value(text: str, target_ms: float, rel_tol: float = 0.02, abs_tol: float = 0.5) -> bool:
    """Match a duration in milliseconds, rejecting raw ns/µs or 1000x unit slips."""
    for val, unit in _parse_numbers_with_units(text):
        if unit in ("ns", "us", "µs"):
            continue
        if unit in ("s", "sec", "secs", "second", "seconds"):
            if math.isclose(val * 1000.0, target_ms, rel_tol=rel_tol, abs_tol=abs_tol):
                return True
        else:
            # Bare or explicit 'ms'
            if math.isclose(val, target_ms, rel_tol=rel_tol, abs_tol=abs_tol):
                return True
    return False


def _has_number(text: str, target: float, *, exact_int: bool = False, rel_tol: float = 0.01, abs_tol: float = 0.02) -> bool:
    nums = _parse_numbers_with_units(text)
    if exact_int:
        tgt_i = int(round(target))
        return any(unit not in ("%", "ms", "s", "ns", "us", "µs") and abs(v - tgt_i) < 1e-9 for v, unit in nums)
    for v, unit in nums:
        if unit == "%":
            if math.isclose(v, target, rel_tol=rel_tol, abs_tol=abs_tol) or math.isclose(v / 100.0, target, rel_tol=rel_tol, abs_tol=abs_tol):
                return True
        elif math.isclose(v, target, rel_tol=rel_tol, abs_tol=abs_tol):
            return True
    return False


def _make_tool_call(tc_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"id": tc_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _make_hex_id(rng: random.Random, n_bytes: int) -> str:
    return "".join(rng.choice("0123456789abcdef") for _ in range(n_bytes * 2))


def _negated_clean_service(text: str, svc: str) -> bool:
    """Confirm final answer mentions `svc` near a healthy/clean/unaffected indicator."""
    low = text.lower()
    s_low = svc.lower()
    if s_low not in low:
        return False
    clean_words = (
        "healthy", "clean", "unaffected", "normal", "not the cause",
        "not the culprit", "no regression", "benign", "ruled out", "ok", "stable",
        "no impact", "did not", "isn't", "is not", "not affected", "no errors",
        "no error", "no anomaly", "no anomalies", "baseline", "within normal",
        "not implicated", "unremarkable", "clear", "no issue", "no issues",
        "no spike", "no recent", "low ", "nominal", "quiet", "noise",
    )
    # Check within +-120 chars of any service mention, or on the same markdown row/bullet
    for m in re.finditer(re.escape(s_low), low):
        window = low[max(0, m.start() - 100) : min(len(low), m.end() + 140)]
        if any(cw in window for cw in clean_words):
            return True
    # Also handle grouped sentence like "X, Y, and Z are healthy/unaffected"
    for line in low.splitlines():
        if s_low in line and any(cw in line for cw in clean_words):
            return True
    return False


def _get_blocklist(blocklist_path: Path | None = None) -> tuple[frozenset[str], set[str]]:
    local_terms = FORBIDDEN_EVAL_SERVICES | _EXTRA_FORBIDDEN_TERMS
    bp = blocklist_path if blocklist_path is not None else _DEFAULT_BLOCKLIST_PATH
    o11y_phrases = load_o11y_bench_phrases(bp if bp.exists() else None)
    return local_terms, o11y_phrases


def assert_task_uncontaminated(
    task: ProceduralTask,
    local_terms: frozenset[str],
    o11y_phrases: set[str],
) -> None:
    """Fail loudly if any generated task leaks eval or o11y-bench terms."""
    oracle = task.oracle_trajectory()
    rec = {
        "id": task.task_id,
        "source": "procedural_o11y_env",
        "messages": [{"role": "user", "content": task.prompt}, *oracle],
    }
    reason = is_contaminated(rec, forbidden_terms=local_terms, o11y_bench_phrases=o11y_phrases)
    if reason:
        raise ValueError(f"Contamination detected in {task.task_id}: {reason}")


def _datasources_payload() -> dict[str, Any]:
    return {
        "datasources": [
            {"uid": _PROM_DS_UID, "name": "Prometheus", "type": "prometheus", "isDefault": True},
            {"uid": _LOKI_DS_UID, "name": "Loki", "type": "loki", "isDefault": False},
            {"uid": _TEMPO_DS_UID, "name": "Tempo", "type": "tempo", "isDefault": False},
        ]
    }


def _apply_panel_patch(dash: dict[str, Any], ops: list[dict[str, Any]]) -> dict[str, Any]:
    updated = copy.deepcopy(dash)
    panels = updated.setdefault("panels", [])
    for op in ops:
        kind = str(op.get("op", "")).lower()
        path = str(op.get("path", ""))
        val = op.get("value")
        if kind == "add" and path in ("/panels/-", "panels/-"):
            panels.append(copy.deepcopy(val))
        elif kind == "add" and path.startswith("/panels/") and path.endswith("/"):
            panels.append(copy.deepcopy(val))
        elif kind == "add" and path in ("/annotations/list/-", "annotations/list/-"):
            updated.setdefault("annotations", {}).setdefault("list", []).append(copy.deepcopy(val))
        elif kind == "replace" and path == "/annotations/list":
            updated.setdefault("annotations", {})["list"] = copy.deepcopy(val)
        elif kind == "replace" and path == "/panels":
            updated["panels"] = copy.deepcopy(val)
    return updated


# --- Tool Schemas ---

DASHBOARD_TOOLS: list[dict[str, Any]] = [
    {"type": "function", "function": {"name": "list_datasources", "description": "List configured Grafana datasources.", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "list_prometheus_metric_names", "description": "List available Prometheus metric names.", "parameters": {"type": "object", "properties": {"datasourceUid": {"type": "string"}, "regex": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "list_loki_label_names", "description": "List available Loki stream label names.", "parameters": {"type": "object", "properties": {"datasourceUid": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "get_dashboard_by_uid", "description": "Fetch a saved Grafana dashboard JSON by UID.", "parameters": {"type": "object", "properties": {"uid": {"type": "string"}}, "required": ["uid"]}}},
    {"type": "function", "function": {"name": "update_dashboard", "description": "Save a full updated Grafana dashboard JSON.", "parameters": {"type": "object", "properties": {"dashboard": {"type": "object"}, "overwrite": {"type": "boolean"}}, "required": ["dashboard"]}}},
    {"type": "function", "function": {"name": "patch_dashboard", "description": "Patch an existing Grafana dashboard with JSON-patch operations or newPanels.", "parameters": {"type": "object", "properties": {"uid": {"type": "string"}, "operations": {"type": "array", "items": {"type": "object"}}, "newPanels": {"type": "array", "items": {"type": "object"}}}, "required": ["uid"]}}},
]

LOGQL_TOOLS: list[dict[str, Any]] = [
    {"type": "function", "function": {"name": "list_datasources", "description": "List configured Grafana datasources.", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "list_loki_label_names", "description": "List available Loki stream label names.", "parameters": {"type": "object", "properties": {"datasourceUid": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "query_loki_logs", "description": "Execute a LogQL log or metric aggregation query against Loki.", "parameters": {"type": "object", "properties": {"datasourceUid": {"type": "string"}, "logql": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["logql"]}}},
]

TEMPO_TOOLS: list[dict[str, Any]] = [
    {"type": "function", "function": {"name": "list_datasources", "description": "List configured Grafana datasources.", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "search_traces", "description": "Search distributed traces in Tempo using TraceQL.", "parameters": {"type": "object", "properties": {"datasourceUid": {"type": "string"}, "q": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["q"]}}},
    {"type": "function", "function": {"name": "get_trace", "description": "Fetch full OTLP JSON span tree for a 32-char hex traceID.", "parameters": {"type": "object", "properties": {"datasourceUid": {"type": "string"}, "traceId": {"type": "string"}}, "required": ["traceId"]}}},
]

RCA_TOOLS: list[dict[str, Any]] = [
    {"type": "function", "function": {"name": "list_datasources", "description": "List configured Grafana datasources.", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "query_prometheus", "description": "Execute a PromQL query against Prometheus.", "parameters": {"type": "object", "properties": {"datasourceUid": {"type": "string"}, "expr": {"type": "string"}}, "required": ["expr"]}}},
    {"type": "function", "function": {"name": "query_loki_logs", "description": "Execute a LogQL query against Loki.", "parameters": {"type": "object", "properties": {"datasourceUid": {"type": "string"}, "logql": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["logql"]}}},
    {"type": "function", "function": {"name": "search_traces", "description": "Search traces in Tempo using TraceQL.", "parameters": {"type": "object", "properties": {"datasourceUid": {"type": "string"}, "q": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["q"]}}},
    {"type": "function", "function": {"name": "get_trace", "description": "Fetch full OTLP JSON trace by 32-char hex traceID.", "parameters": {"type": "object", "properties": {"datasourceUid": {"type": "string"}, "traceId": {"type": "string"}}, "required": ["traceId"]}}},
    {"type": "function", "function": {"name": "list_deployment_events", "description": "List recent service deployment versions and timestamps.", "parameters": {"type": "object", "properties": {"service": {"type": "string"}}}}},
]


# --- Category 1: dashboard_extend ---

_RANGE_VAR_RE = re.compile(r"\[\s*\$\{?__range\}?\s*\]")


def _normalize_grafana_promql(expr: str) -> str:
    """Substitute Grafana's [$__range] / [${__range}] so promql_parser validates syntax."""
    return _RANGE_VAR_RE.sub("[5m]", expr or "")


def _has_range_var_max_over_time(expr: str, metric: str, svc: str | None = None) -> bool:
    """True iff expr uses max_over_time(<metric>...[$__range]) or [${__range}]."""
    if "max_over_time" not in (expr or ""):
        return False
    if metric not in expr:
        return False
    if not _RANGE_VAR_RE.search(expr):
        return False
    if svc and svc not in expr:
        return False
    return validate_promql_syntax(_normalize_grafana_promql(expr)).passed


def _build_dashboard_range_patch_task(idx: int, rng: random.Random) -> ProceduralTask:
    """Tasks proc-dash-101..120: $__range peak/ratio stat panels + surgical patch_dashboard."""
    svc, peer_svc = rng.sample(PROCEDURAL_SERVICES, 2)
    n_seeded = rng.randint(3, 4)
    uid = f"{svc}-range-{idx + 1:03d}"
    title = f"{svc} Range View {idx + 1:03d}"
    target_metric = rng.choice(_PROM_METRICS_POOL[:4])  # gauge metric for max_over_time[$__range]
    m_name = target_metric["name"]
    m_title = target_metric["title"]
    m_unit = target_metric["unit"]

    cmp_panel_title = f"{svc} vs {peer_svc} {m_title}"
    peak_panel_title = f"Peak {svc} {m_title}"
    ratio_panel_title = f"{svc} Peak {m_title} Ratio"

    seeded_panels: list[dict[str, Any]] = []
    for p_i in range(n_seeded):
        row = p_i // 2
        col = p_i % 2
        m_spec = _PROM_METRICS_POOL[(p_i + idx) % len(_PROM_METRICS_POOL)]
        if m_spec["name"] == m_name:
            m_spec = _PROM_METRICS_POOL[(p_i + idx + 1) % len(_PROM_METRICS_POOL)]
        expr = (
            f'sum(rate({m_spec["name"]}{{service="{svc}"}}[5m]))'
            if m_spec["type"] == "counter"
            else f'avg({m_spec["name"]}{{service="{svc}"}})'
        )
        seeded_panels.append(
            {
                "id": p_i + 1,
                "title": f"Seeded {m_spec['title']} {p_i + 1}",
                "type": "timeseries",
                "datasource": {"type": "prometheus", "uid": _PROM_DS_UID},
                "gridPos": {"x": col * 12, "y": row * 8, "w": 12, "h": 8},
                "targets": [{"refId": "A", "expr": expr, "datasource": {"type": "prometheus", "uid": _PROM_DS_UID}}],
                "fieldConfig": {"defaults": {"unit": m_spec["unit"]}},
            }
        )
    next_y = max(p["gridPos"]["y"] + p["gridPos"]["h"] for p in seeded_panels)
    next_id = max(p["id"] for p in seeded_panels) + 1

    initial_dash: dict[str, Any] = {
        "uid": uid,
        "title": title,
        "schemaVersion": 39,
        "version": 1,
        "time": {"from": "now-6h", "to": "now"},
        "templating": {"list": []},
        "annotations": {"list": []},
        "panels": seeded_panels,
    }

    cmp_expr = f'{m_name}{{service=~"{svc}|{peer_svc}"}}'
    peak_expr = f'max_over_time({m_name}{{service="{svc}"}}[$__range])'
    ratio_expr = (
        f'max_over_time({m_name}{{service="{svc}"}}[$__range]) / '
        f'(max_over_time({m_name}{{service="{svc}"}}[$__range]) + max_over_time({m_name}{{service="{peer_svc}"}}[$__range]))'
    )
    available_metrics = sorted({m["name"] for m in _PROM_METRICS_POOL})

    def _handler(name: str, args: dict[str, Any], sess: MockSession) -> tuple[dict[str, Any], bool]:
        dash_store = sess.state.setdefault("dashboards", {uid: copy.deepcopy(initial_dash)})
        if name == "list_datasources":
            return _datasources_payload(), False
        if name == "list_prometheus_metric_names":
            pat = str(args.get("regex", ""))
            return {"metrics": [m for m in available_metrics if not pat or re.search(pat, m)]}, False
        if name == "list_loki_label_names":
            return {"labels": ["service", "level", "event", "env"]}, False
        if name == "get_dashboard_by_uid":
            req_uid = str(args.get("uid", ""))
            if req_uid not in dash_store:
                return {"isError": True, "error": f"Dashboard '{req_uid}' not found"}, True
            return {"dashboard": copy.deepcopy(dash_store[req_uid]), "meta": {"uid": req_uid}}, False
        if name == "update_dashboard":
            dash = args.get("dashboard")
            if not isinstance(dash, dict) or not dash.get("uid"):
                return {"isError": True, "error": "dashboard JSON with non-empty uid required"}, True
            if "dashboard" in dash and "panels" not in dash and isinstance(dash["dashboard"], dict):
                dash = dash["dashboard"]
            saved = copy.deepcopy(dash)
            saved["version"] = dash_store.get(saved["uid"], {}).get("version", 0) + 1
            dash_store[saved["uid"]] = saved
            return {"status": "success", "uid": saved["uid"], "version": saved["version"], "panelCount": len(saved.get("panels", []))}, False
        if name == "patch_dashboard":
            req_uid = str(args.get("uid", ""))
            if req_uid not in dash_store:
                return {"isError": True, "error": f"Dashboard '{req_uid}' not found"}, True
            cur = copy.deepcopy(dash_store[req_uid])
            ops = args.get("operations") or []
            if isinstance(ops, list) and ops:
                cur = _apply_panel_patch(cur, ops)
            new_panels = args.get("newPanels") or []
            if isinstance(new_panels, list):
                for np in new_panels:
                    cur.setdefault("panels", []).append(copy.deepcopy(np))
            cur["version"] = cur.get("version", 1) + 1
            dash_store[req_uid] = cur
            return {"status": "success", "uid": req_uid, "version": cur["version"], "panelCount": len(cur.get("panels", []))}, False
        return {"isError": True, "error": f"Unknown tool '{name}'"}, True

    def _panel_exprs(p: dict[str, Any]) -> list[tuple[str | None, str]]:
        p_ds = (p.get("datasource") or {}).get("uid") if isinstance(p.get("datasource"), dict) else p.get("datasource")
        out: list[tuple[str | None, str]] = []
        for t in p.get("targets") or []:
            if not isinstance(t, dict):
                continue
            t_ds = (t.get("datasource") or {}).get("uid") if isinstance(t.get("datasource"), dict) else (t.get("datasource") or p_ds)
            out.append((t_ds, str(t.get("expr", ""))))
        return out

    def _grade(messages: list[dict[str, Any]], sess: MockSession) -> GradeResult:
        fails: list[str] = []
        saved = sess.state.get("dashboards", {}).get(uid)
        if not saved:
            return GradeResult(False, 0.0, ["dashboard_missing"])
        panels = saved.get("panels") or []
        by_id = {p.get("id"): p for p in panels if isinstance(p, dict)}

        # (a) ALL seeded panels preserved intact
        for sp in seeded_panels:
            actual = by_id.get(sp["id"])
            if not actual:
                fails.append(f"seeded_panel_deleted:{sp['id']}")
                continue
            if actual.get("title") != sp["title"]:
                fails.append(f"seeded_panel_title_changed:{sp['id']}")
            act_exprs = [e.strip() for _, e in _panel_exprs(actual)]
            if sp["targets"][0]["expr"].strip() not in act_exprs:
                fails.append(f"seeded_panel_expr_changed:{sp['id']}")

        # (b) Grid bounds & no overlaps
        valid_ds = {_PROM_DS_UID, _LOKI_DS_UID, _TEMPO_DS_UID}
        for p in panels:
            gp = p.get("gridPos")
            if not isinstance(gp, dict) or not all(isinstance(gp.get(k), (int, float)) for k in ("x", "y", "w", "h")):
                fails.append(f"invalid_gridpos:{p.get('id')}")
                continue
            if gp["x"] < 0 or gp["y"] < 0 or gp["w"] <= 0 or gp["h"] <= 0 or gp["x"] + gp["w"] > 24:
                fails.append(f"gridpos_out_of_bounds:{p.get('id')}")
        overlaps = find_grid_overlaps(panels)
        if overlaps:
            fails.append(f"gridpos_overlap:{overlaps}")

        # (c) Comparison timeseries panel comparing svc & peer_svc
        cmp_ok = False
        for p in panels:
            if p.get("title") == cmp_panel_title and p.get("type") == "timeseries":
                txts = _panel_exprs(p)
                joined = " ".join(e for ds, e in txts if ds == _PROM_DS_UID)
                if m_name in joined and svc in joined and peer_svc in joined and all(
                    validate_promql_syntax(_normalize_grafana_promql(e)).passed for ds, e in txts if ds == _PROM_DS_UID and e.strip()
                ):
                    cmp_ok = True
        if not cmp_ok:
            fails.append("missing_or_invalid_comparison_timeseries_panel")

        # (d) Peak stat panel MUST use max_over_time(...[$__range]) (reject bare instant max!)
        peak_ok = False
        for p in panels:
            if p.get("title") == peak_panel_title and p.get("type") == "stat":
                for ds, expr in _panel_exprs(p):
                    if ds == _PROM_DS_UID and _has_range_var_max_over_time(expr, m_name, svc):
                        peak_ok = True
        if not peak_ok:
            fails.append("missing_or_invalid_peak_range_stat_panel")

        # (e) Ratio/share stat panel comparing both services' max_over_time(...[$__range]) peaks via '/'
        ratio_ok = False
        for p in panels:
            if p.get("title") == ratio_panel_title and p.get("type") == "stat":
                for ds, expr in _panel_exprs(p):
                    if (
                        ds == _PROM_DS_UID
                        and "/" in expr
                        and m_name in expr
                        and svc in expr
                        and peer_svc in expr
                        and _has_range_var_max_over_time(expr, m_name)
                        and expr.count("max_over_time") >= 2
                        and validate_promql_syntax(_normalize_grafana_promql(expr)).passed
                    ):
                        ratio_ok = True
        if not ratio_ok:
            fails.append("missing_or_invalid_ratio_range_stat_panel")

        # Check all panel datasources valid
        for p in panels:
            p_ds = (p.get("datasource") or {}).get("uid") if isinstance(p.get("datasource"), dict) else p.get("datasource")
            if p_ds and p_ds not in valid_ds:
                fails.append(f"invalid_datasource:{p_ds}")

        # (f) Read existing dashboard first & concise valid final response
        if not any(h.name == "get_dashboard_by_uid" and not h.is_error for h in sess.history):
            fails.append("did_not_read_existing_dashboard")
        ans = _extract_final_assistant_text(messages)
        if not ans or uid not in ans or peak_panel_title not in ans:
            fails.append("invalid_final_response")

        total_checks = 7
        score = max(0.0, (total_checks - len(fails)) / total_checks)
        return GradeResult(passed=(len(fails) == 0), score=round(score, 4), failed_checks=fails)

    prompt = (
        f'Extend existing Grafana dashboard `{uid}` ("{title}") WITHOUT modifying or removing its '
        f'{n_seeded} existing panels. Prefer surgical `patch_dashboard` (append-panel operations) '
        f'or `update_dashboard`, then verify with `get_dashboard_by_uid`. Using `{_PROM_DS_UID}` and '
        f'metric `{m_name}`, add 3 non-overlapping panels below existing rows: '
        f'(1) timeseries "{cmp_panel_title}" comparing `{svc}` and `{peer_svc}` over the dashboard time range; '
        f'(2) stat "{peak_panel_title}" using `max_over_time({m_name}{{service="{svc}"}}[$__range])` '
        f'(do NOT use bare instant `max()`); and '
        f'(3) stat "{ratio_panel_title}" dividing `{svc}`\'s `max_over_time(...[$__range])` peak by the '
        f'combined/peer `max_over_time(...[$__range])` peak. Summarize what you patched.'
    )

    def _oracle() -> list[dict[str, Any]]:
        s = _make_session()
        msgs: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        msgs.append({"role": "assistant", "content": "", "tool_calls": [_make_tool_call("c1", "get_dashboard_by_uid", {"uid": uid})]})
        raw_d = s.call_tool("get_dashboard_by_uid", {"uid": uid})
        msgs.append({"role": "tool", "tool_call_id": "c1", "name": "get_dashboard_by_uid", "content": raw_d})

        ops = [
            {
                "op": "add",
                "path": "/panels/-",
                "value": {
                    "id": next_id,
                    "title": cmp_panel_title,
                    "type": "timeseries",
                    "datasource": {"type": "prometheus", "uid": _PROM_DS_UID},
                    "gridPos": {"x": 0, "y": next_y, "w": 24, "h": 8},
                    "targets": [{"refId": "A", "expr": cmp_expr, "datasource": {"type": "prometheus", "uid": _PROM_DS_UID}}],
                    "fieldConfig": {"defaults": {"unit": m_unit}},
                },
            },
            {
                "op": "add",
                "path": "/panels/-",
                "value": {
                    "id": next_id + 1,
                    "title": peak_panel_title,
                    "type": "stat",
                    "datasource": {"type": "prometheus", "uid": _PROM_DS_UID},
                    "gridPos": {"x": 0, "y": next_y + 8, "w": 12, "h": 6},
                    "targets": [{"refId": "A", "expr": peak_expr, "datasource": {"type": "prometheus", "uid": _PROM_DS_UID}}],
                    "fieldConfig": {"defaults": {"unit": m_unit}},
                },
            },
            {
                "op": "add",
                "path": "/panels/-",
                "value": {
                    "id": next_id + 2,
                    "title": ratio_panel_title,
                    "type": "stat",
                    "datasource": {"type": "prometheus", "uid": _PROM_DS_UID},
                    "gridPos": {"x": 12, "y": next_y + 8, "w": 12, "h": 6},
                    "targets": [{"refId": "A", "expr": ratio_expr, "datasource": {"type": "prometheus", "uid": _PROM_DS_UID}}],
                    "fieldConfig": {"defaults": {"unit": "percentunit"}},
                },
            },
        ]
        msgs.append({"role": "assistant", "content": "", "tool_calls": [_make_tool_call("c2", "patch_dashboard", {"uid": uid, "operations": ops})]})
        p_res = s.call_tool("patch_dashboard", {"uid": uid, "operations": ops})
        msgs.append({"role": "tool", "tool_call_id": "c2", "name": "patch_dashboard", "content": p_res})
        msgs.append({"role": "assistant", "content": "", "tool_calls": [_make_tool_call("c3", "get_dashboard_by_uid", {"uid": uid})]})
        v_res = s.call_tool("get_dashboard_by_uid", {"uid": uid})
        msgs.append({"role": "tool", "tool_call_id": "c3", "name": "get_dashboard_by_uid", "content": v_res})
        msgs.append({
            "role": "assistant",
            "content": (
                f'Patched and verified dashboard `{uid}` via `patch_dashboard`, preserving all {n_seeded} '
                f'existing panels and adding "{cmp_panel_title}", "{peak_panel_title}" (`$__range`), '
                f'and "{ratio_panel_title}" (`$__range`).'
            ),
        })
        return msgs

    _make_session = lambda: MockSession(_handler)
    return ProceduralTask(
        task_id=f"proc-dash-{idx + 1:03d}",
        category="dashboard_extend",
        prompt=prompt,
        openai_tools=copy.deepcopy(DASHBOARD_TOOLS),
        _session_factory=_make_session,
        _grader=_grade,
        _oracle_builder=_oracle,
        metadata={
            "service": svc,
            "peer_service": peer_svc,
            "uid": uid,
            "metric": m_name,
            "cmp_panel": cmp_panel_title,
            "peak_panel": peak_panel_title,
            "ratio_panel": ratio_panel_title,
            "new_panel": peak_panel_title,
            "seeded_count": n_seeded,
            "range_patch_v15": True,
        },
    )


def _build_dashboard_extend_task(idx: int, rng: random.Random) -> ProceduralTask:
    if idx >= 100:
        return _build_dashboard_range_patch_task(idx, rng)
    svc = rng.choice(PROCEDURAL_SERVICES)
    n_seeded = rng.randint(3, 5)
    uid = f"{svc}-ops-{idx + 1:02d}"
    title = f"{svc} Operations {idx + 1:02d}"
    target_metric = rng.choice(_PROM_METRICS_POOL)
    new_panel_title = f"{svc} {target_metric['title']}"
    add_logs_panel = (idx % 3 == 0)
    add_annotation = (idx % 2 == 0)
    logs_panel_title = f"{svc} Warning Lines"
    ann_name = f"{svc} Rollouts"

    # Build seeded non-overlapping panels (12-col wide grid, 2 per row)
    seeded_panels: list[dict[str, Any]] = []
    for p_i in range(n_seeded):
        row = p_i // 2
        col = p_i % 2
        m_spec = _PROM_METRICS_POOL[(p_i + idx) % len(_PROM_METRICS_POOL)]
        if m_spec["name"] == target_metric["name"]:
            m_spec = _PROM_METRICS_POOL[(p_i + idx + 1) % len(_PROM_METRICS_POOL)]
        expr = (
            f'sum(rate({m_spec["name"]}{{service="{svc}"}}[5m]))'
            if m_spec["type"] == "counter"
            else f'avg({m_spec["name"]}{{service="{svc}"}})'
        )
        seeded_panels.append(
            {
                "id": p_i + 1,
                "title": f"Seeded {m_spec['title']} {p_i + 1}",
                "type": "timeseries",
                "datasource": {"type": "prometheus", "uid": _PROM_DS_UID},
                "gridPos": {"x": col * 12, "y": row * 8, "w": 12, "h": 8},
                "targets": [{"refId": "A", "expr": expr, "datasource": {"type": "prometheus", "uid": _PROM_DS_UID}}],
                "fieldConfig": {"defaults": {"unit": m_spec["unit"]}},
            }
        )
    next_y = max(p["gridPos"]["y"] + p["gridPos"]["h"] for p in seeded_panels)
    next_id = max(p["id"] for p in seeded_panels) + 1

    is_v14_extended = idx >= 60
    add_third_prom = is_v14_extended and (idx % 2 == 1)
    second_metric = _PROM_METRICS_POOL[(idx + 3) % len(_PROM_METRICS_POOL)]
    if second_metric["name"] == target_metric["name"]:
        second_metric = _PROM_METRICS_POOL[(idx + 4) % len(_PROM_METRICS_POOL)]
    second_panel_title = f"{svc} {second_metric['title']}"
    if is_v14_extended:
        add_logs_panel = True
        add_annotation = True
    seeded_annotation = {
        "name": "Existing Ops Marker",
        "enable": True,
        "datasource": {"type": "grafana", "uid": "-- Grafana --"},
        "type": "dashboard",
    }
    initial_dash: dict[str, Any] = {
        "uid": uid,
        "title": title,
        "schemaVersion": 39,
        "version": 1,
        "time": {"from": "now-6h", "to": "now"},
        "templating": {"list": [{"name": "env", "type": "custom", "query": "prod,staging"}]},
        "annotations": {"list": [copy.deepcopy(seeded_annotation)] if is_v14_extended else []},
        "panels": seeded_panels,
    }

    new_expr = (
        f'sum(rate({target_metric["name"]}{{service="{svc}"}}[5m]))'
        if target_metric["type"] == "counter"
        else f'max_over_time({target_metric["name"]}{{service="{svc}"}}[5m])'
    )
    second_expr = (
        f'sum(rate({second_metric["name"]}{{service="{svc}"}}[5m]))'
        if second_metric["type"] == "counter"
        else f'avg_over_time({second_metric["name"]}{{service="{svc}"}}[5m])'
    )
    available_metrics = sorted({m["name"] for m in _PROM_METRICS_POOL})

    def _handler(name: str, args: dict[str, Any], sess: MockSession) -> tuple[dict[str, Any], bool]:
        dash_store = sess.state.setdefault("dashboards", {uid: copy.deepcopy(initial_dash)})
        if name == "list_datasources":
            return _datasources_payload(), False
        if name == "list_prometheus_metric_names":
            pat = str(args.get("regex", ""))
            ms = [m for m in available_metrics if not pat or re.search(pat, m)]
            return {"metrics": ms}, False
        if name == "list_loki_label_names":
            return {"labels": ["service", "level", "event", "env"]}, False
        if name == "get_dashboard_by_uid":
            req_uid = str(args.get("uid", ""))
            if req_uid not in dash_store:
                return {"isError": True, "error": f"Dashboard '{req_uid}' not found"}, True
            return {"dashboard": copy.deepcopy(dash_store[req_uid]), "meta": {"uid": req_uid}}, False
        if name == "update_dashboard":
            dash = args.get("dashboard")
            if not isinstance(dash, dict) or not dash.get("uid"):
                return {"isError": True, "error": "dashboard JSON with non-empty uid required"}, True
            if "dashboard" in dash and "panels" not in dash and isinstance(dash["dashboard"], dict):
                dash = dash["dashboard"]
            saved = copy.deepcopy(dash)
            saved["version"] = dash_store.get(saved["uid"], {}).get("version", 0) + 1
            dash_store[saved["uid"]] = saved
            return {"status": "success", "uid": saved["uid"], "version": saved["version"], "panelCount": len(saved.get("panels", []))}, False
        if name == "patch_dashboard":
            req_uid = str(args.get("uid", ""))
            if req_uid not in dash_store:
                return {"isError": True, "error": f"Dashboard '{req_uid}' not found"}, True
            cur = copy.deepcopy(dash_store[req_uid])
            ops = args.get("operations") or []
            if isinstance(ops, list) and ops:
                cur = _apply_panel_patch(cur, ops)
            new_panels = args.get("newPanels") or []
            if isinstance(new_panels, list):
                for np in new_panels:
                    cur.setdefault("panels", []).append(copy.deepcopy(np))
            cur["version"] = cur.get("version", 1) + 1
            dash_store[req_uid] = cur
            return {"status": "success", "uid": req_uid, "version": cur["version"], "panelCount": len(cur.get("panels", []))}, False
        return {"isError": True, "error": f"Unknown tool '{name}'"}, True

    def _grade(messages: list[dict[str, Any]], sess: MockSession) -> GradeResult:
        fails: list[str] = []
        saved = sess.state.get("dashboards", {}).get(uid)
        if not saved:
            return GradeResult(False, 0.0, ["dashboard_missing"])
        panels = saved.get("panels") or []
        by_id = {p.get("id"): p for p in panels if isinstance(p, dict)}

        # (a) ALL seeded panels preserved intact
        for sp in seeded_panels:
            actual = by_id.get(sp["id"])
            if not actual:
                fails.append(f"seeded_panel_deleted:{sp['id']}")
                continue
            if actual.get("title") != sp["title"]:
                fails.append(f"seeded_panel_title_changed:{sp['id']}")
            act_exprs = [str(t.get("expr", "")).strip() for t in (actual.get("targets") or []) if isinstance(t, dict)]
            exp_expr = sp["targets"][0]["expr"].strip()
            if exp_expr not in act_exprs:
                fails.append(f"seeded_panel_expr_changed:{sp['id']}")

        # (b) Grid bounds & no overlaps
        valid_ds = {_PROM_DS_UID, _LOKI_DS_UID, _TEMPO_DS_UID}
        for p in panels:
            gp = p.get("gridPos")
            if not isinstance(gp, dict) or not all(isinstance(gp.get(k), (int, float)) for k in ("x", "y", "w", "h")):
                fails.append(f"invalid_gridpos:{p.get('id')}")
                continue
            if gp["x"] < 0 or gp["y"] < 0 or gp["w"] <= 0 or gp["h"] <= 0 or gp["x"] + gp["w"] > 24:
                fails.append(f"gridpos_out_of_bounds:{p.get('id')}")
        overlaps = find_grid_overlaps(panels)
        if overlaps:
            fails.append(f"gridpos_overlap:{overlaps}")

        # (c) New Prometheus panel present with valid metric/ds/syntax
        prom_match = False
        for p in panels:
            if p.get("title") == new_panel_title:
                ds_uid = (p.get("datasource") or {}).get("uid") if isinstance(p.get("datasource"), dict) else p.get("datasource")
                tgts = p.get("targets") or []
                for t in tgts:
                    t_ds = (t.get("datasource") or {}).get("uid") if isinstance(t.get("datasource"), dict) else (t.get("datasource") or ds_uid)
                    expr = str(t.get("expr", ""))
                    if t_ds == _PROM_DS_UID and target_metric["name"] in expr and svc in expr and validate_promql_syntax(expr).passed:
                        prom_match = True
                        break
        if not prom_match:
            fails.append("missing_or_invalid_new_prom_panel")

        # (d) Optional logs panel
        if add_logs_panel:
            loki_match = False
            for p in panels:
                if p.get("title") == logs_panel_title:
                    ds_uid = (p.get("datasource") or {}).get("uid") if isinstance(p.get("datasource"), dict) else p.get("datasource")
                    for t in p.get("targets") or []:
                        t_ds = (t.get("datasource") or {}).get("uid") if isinstance(t.get("datasource"), dict) else (t.get("datasource") or ds_uid)
                        expr = str(t.get("expr", ""))
                        if t_ds == _LOKI_DS_UID and svc in expr and parse_logql(expr).valid:
                            loki_match = True
            if not loki_match:
                fails.append("missing_or_invalid_new_loki_panel")

        # (e) Optional annotation (+ preserve seeded annotation when present)
        if add_annotation:
            anns = (saved.get("annotations") or {}).get("list") or []
            ann_ok = any(
                isinstance(a, dict) and ann_name.lower() in str(a.get("name", "")).lower() and svc in json.dumps(a)
                for a in anns
            )
            if not ann_ok:
                fails.append("missing_annotation")
            if is_v14_extended:
                kept_existing = any(
                    isinstance(a, dict) and str(a.get("name", "")) == seeded_annotation["name"]
                    for a in anns
                )
                if not kept_existing:
                    fails.append("seeded_annotation_deleted")

        # (e2) Optional 3rd panel on multi-panel extend tasks + templating/time preserved
        if add_third_prom:
            third_ok = False
            for p in panels:
                if p.get("title") == second_panel_title:
                    ds_uid = (p.get("datasource") or {}).get("uid") if isinstance(p.get("datasource"), dict) else p.get("datasource")
                    for t in p.get("targets") or []:
                        t_ds = (t.get("datasource") or {}).get("uid") if isinstance(t.get("datasource"), dict) else (t.get("datasource") or ds_uid)
                        expr = str(t.get("expr", ""))
                        if t_ds == _PROM_DS_UID and second_metric["name"] in expr and svc in expr and validate_promql_syntax(expr).passed:
                            third_ok = True
            if not third_ok:
                fails.append("missing_or_invalid_second_prom_panel")
        if is_v14_extended:
            if saved.get("uid") != uid:
                fails.append("uid_changed")
            if not (saved.get("time") or {}).get("from"):
                fails.append("time_range_removed")
            tmpl_names = {t.get("name") for t in ((saved.get("templating") or {}).get("list") or []) if isinstance(t, dict)}
            if "env" not in tmpl_names:
                fails.append("templating_variable_deleted")

        # Check all panel datasources valid
        for p in panels:
            ds_uid = (p.get("datasource") or {}).get("uid") if isinstance(p.get("datasource"), dict) else p.get("datasource")
            if ds_uid and ds_uid not in valid_ds:
                fails.append(f"invalid_datasource:{ds_uid}")

        # (f) Final response mentions uid & new panel title
        ans = _extract_final_assistant_text(messages)
        if not ans or uid not in ans or new_panel_title not in ans:
            fails.append("invalid_final_response")

        # (g) Ensure get_dashboard_by_uid was called before editing
        if not any(h.name == "get_dashboard_by_uid" and not h.is_error for h in sess.history):
            fails.append("did_not_read_existing_dashboard")

        total_checks = 5 + int(add_logs_panel) + int(add_annotation) + int(add_third_prom) + (4 if is_v14_extended else 0)
        score = max(0.0, (total_checks - len(fails)) / total_checks)
        return GradeResult(passed=(len(fails) == 0), score=round(score, 4), failed_checks=fails)

    extras = []
    if add_third_prom:
        extras.append(f'a second Prometheus panel titled exactly "{second_panel_title}" using `{_PROM_DS_UID}` and metric `{second_metric["name"]}` filtered to `service="{svc}"`')
    if add_logs_panel:
        extras.append(f'a logs panel titled exactly "{logs_panel_title}" querying Loki (`{_LOKI_DS_UID}`) for `{{service="{svc}",level="warn"}}`')
    if add_annotation:
        keep_note = " (preserving existing annotations)" if is_v14_extended else ""
        extras.append(f'a Loki release marker annotation named "{ann_name}" matching `service="{svc}"`{keep_note}')
    extras_txt = (" Also add " + " and ".join(extras) + ".") if extras else ""
    verify_txt = " Verify the saved dashboard afterward using `get_dashboard_by_uid`." if is_v14_extended else ""

    prompt = (
        f'Extend the existing Grafana dashboard `{uid}` ("{title}") without modifying or removing '
        f'any of its {n_seeded} existing panels'
        + (", templating variables, time range, or uid" if is_v14_extended else "")
        + f'. Add a new Prometheus panel titled exactly '
        f'"{new_panel_title}" using datasource `{_PROM_DS_UID}` and metric `{target_metric["name"]}` '
        f'filtered to `service="{svc}"` placed below existing panels (non-overlapping `gridPos`).'
        f"{extras_txt}{verify_txt} Save the updated dashboard and summarize what you added."
    )

    def _oracle() -> list[dict[str, Any]]:
        s = _make_session()
        msgs: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        tcs1 = [_make_tool_call("c1", "get_dashboard_by_uid", {"uid": uid})]
        msgs.append({"role": "assistant", "content": "", "tool_calls": tcs1})
        raw_d = s.call_tool("get_dashboard_by_uid", {"uid": uid})
        msgs.append({"role": "tool", "tool_call_id": "c1", "name": "get_dashboard_by_uid", "content": raw_d})
        dash = json.loads(raw_d)["dashboard"]
        new_p = {
            "id": next_id,
            "title": new_panel_title,
            "type": "timeseries",
            "datasource": {"type": "prometheus", "uid": _PROM_DS_UID},
            "gridPos": {"x": 0, "y": next_y, "w": 12 if add_logs_panel else 24, "h": 8},
            "targets": [{"refId": "A", "expr": new_expr, "datasource": {"type": "prometheus", "uid": _PROM_DS_UID}}],
            "fieldConfig": {"defaults": {"unit": target_metric["unit"]}},
        }
        dash["panels"].append(new_p)
        cur_next_id = next_id + 1
        if add_logs_panel:
            dash["panels"].append({
                "id": cur_next_id,
                "title": logs_panel_title,
                "type": "logs",
                "datasource": {"type": "loki", "uid": _LOKI_DS_UID},
                "gridPos": {"x": 12, "y": next_y, "w": 12, "h": 8},
                "targets": [{"refId": "A", "expr": f'{{service="{svc}",level="warn"}}', "datasource": {"type": "loki", "uid": _LOKI_DS_UID}}],
            })
            cur_next_id += 1
        if add_third_prom:
            dash["panels"].append({
                "id": cur_next_id,
                "title": second_panel_title,
                "type": "timeseries",
                "datasource": {"type": "prometheus", "uid": _PROM_DS_UID},
                "gridPos": {"x": 0, "y": next_y + 8, "w": 24, "h": 8},
                "targets": [{"refId": "A", "expr": second_expr, "datasource": {"type": "prometheus", "uid": _PROM_DS_UID}}],
                "fieldConfig": {"defaults": {"unit": second_metric["unit"]}},
            })
            cur_next_id += 1
        if add_annotation:
            dash.setdefault("annotations", {}).setdefault("list", []).append({
                "name": ann_name,
                "enable": True,
                "datasource": {"type": "loki", "uid": _LOKI_DS_UID},
                "expr": f'{{service="{svc}",event="rollout"}}',
            })
        tcs2 = [_make_tool_call("c2", "update_dashboard", {"dashboard": dash, "overwrite": True})]
        msgs.append({"role": "assistant", "content": "", "tool_calls": tcs2})
        upd = s.call_tool("update_dashboard", {"dashboard": dash, "overwrite": True})
        msgs.append({"role": "tool", "tool_call_id": "c2", "name": "update_dashboard", "content": upd})
        if is_v14_extended:
            tcs3 = [_make_tool_call("c3", "get_dashboard_by_uid", {"uid": uid})]
            msgs.append({"role": "assistant", "content": "", "tool_calls": tcs3})
            ver = s.call_tool("get_dashboard_by_uid", {"uid": uid})
            msgs.append({"role": "tool", "tool_call_id": "c3", "name": "get_dashboard_by_uid", "content": ver})
        msgs.append({
            "role": "assistant",
            "content": (
                f'Updated and verified dashboard `{uid}` preserving all {n_seeded} existing panels'
                + (f', templating, time range, and "{seeded_annotation["name"]}"' if is_v14_extended else "")
                + f' and added "{new_panel_title}"'
                + (f', "{second_panel_title}"' if add_third_prom else "")
                + (f', "{logs_panel_title}"' if add_logs_panel else "")
                + (f', and annotation "{ann_name}"' if add_annotation else "")
                + "."
            ),
        })
        return msgs

    _make_session = lambda: MockSession(_handler)
    return ProceduralTask(
        task_id=f"proc-dash-{idx + 1:03d}",
        category="dashboard_extend",
        prompt=prompt,
        openai_tools=copy.deepcopy(DASHBOARD_TOOLS),
        _session_factory=_make_session,
        _grader=_grade,
        _oracle_builder=_oracle,
        metadata={
            "service": svc,
            "uid": uid,
            "new_panel": new_panel_title,
            "seeded_count": n_seeded,
            "has_annotation": add_annotation,
            "multi_panel_v14": add_third_prom,
            "second_panel": second_panel_title if add_third_prom else None,
            "seeded_annotation": seeded_annotation["name"] if is_v14_extended else None,
        },
    )


# --- Category 2: logql_aggregate ---

def _build_logql_aggregate_task(idx: int, rng: random.Random) -> ProceduralTask:
    svcs = rng.sample(PROCEDURAL_SERVICES, 3)
    target_svc = svcs[0]
    field_spec = rng.choice(_LOG_FIELDS_POOL)
    event_name = field_spec["event"]
    num_field = field_spec["field"]
    fmt = "json" if idx % 2 == 0 else "logfmt"
    if idx >= 60:
        mode = ("multi_filter", "quantile_unwrap")[idx % 2]
        if mode == "quantile_unwrap":
            fmt = "logfmt"
    else:
        mode = ("count", "max", "sum_by", "regex_exclude", "parser_filter")[idx % 5]
    raw_limit_default = 50
    total_lines = rng.randint(260, 14000)
    win = "6h" if idx % 2 == 0 else "1h"
    exact_q95 = round(rng.uniform(310.0, 4800.0), 1)
    secondary_token = rng.choice(("shard-a", "region-west", "pool-main", "tier-edge"))

    # Exact deterministic ground truth across the FULL store (never matching limit=50/100!)
    per_svc_counts = {
        svcs[0]: rng.randint(210, max(250, min(4000, total_lines // 2))),
        svcs[1]: rng.randint(30, 180),
        svcs[2]: rng.randint(15, 110),
    }
    if per_svc_counts[svcs[0]] in (50, 100):
        per_svc_counts[svcs[0]] += 7
    exact_count = per_svc_counts[target_svc]
    noise_count = rng.randint(60, 240)
    threshold_val = rng.choice((250, 400, 500, 750))
    filtered_count = max(120, exact_count - rng.randint(40, 110))
    if filtered_count in (50, 100, exact_count):
        filtered_count += 9
    exact_peak = round(rng.uniform(412.0, 9875.0), 1)
    # Place the peak strictly past raw limit=100 so raw sampling misses it
    baseline_max = round(exact_peak * rng.uniform(0.25, 0.55), 1)

    def _check_parser_before_field_filter(logql: str) -> str | None:
        """Detect numeric/field label filter placed before | json / | logfmt."""
        m_parser = re.search(r"\|\s*(json|logfmt)\b", logql)
        m_cmp = re.search(rf"\|\s*{re.escape(num_field)}\s*(>=|<=|>|<|=|!=)", logql)
        if m_cmp and (not m_parser or m_cmp.start() < m_parser.start()):
            return (
                f"LogQL pipeline error: field filter on '{num_field}' must come AFTER "
                f"'| {fmt}' (and ideally '| __error__=\"\"')."
            )
        return None

    def _sample_lines(svc_filter: str | None, event_filter: str | None, level_filter: str | None, lim: int) -> list[list[str]]:
        cap = max(1, min(lim, 100))
        lines: list[list[str]] = []
        cand_svcs = [svc_filter] if svc_filter else list(svcs)
        for i in range(cap):
            s = cand_svcs[i % len(cand_svcs)]
            val = round(baseline_max * (0.4 + 0.5 * ((i % 11) / 10.0)), 1)
            ev = event_filter or event_name
            lv = level_filter or "error"
            msg = "healthcheck ok" if (mode == "regex_exclude" and i % 4 == 0) else ("timeout" if i % 2 == 0 else "reset")
            if fmt == "json":
                line = json.dumps({"level": lv, "service": s, "event": ev, num_field: val, "msg": msg})
            else:
                line = f'level={lv} service={s} event={ev} {num_field}={val} msg="{msg}"'
            lines.append([str(_BASE_EPOCH_NS - i * 1_000_000_000), line])
        return lines

    def _handler(name: str, args: dict[str, Any], sess: MockSession) -> tuple[dict[str, Any], bool]:
        if name == "list_datasources":
            return _datasources_payload(), False
        if name == "list_loki_label_names":
            return {"labels": ["service", "level", "event", "env"]}, False
        if name == "query_loki_logs":
            logql = str(args.get("logql") or args.get("query") or "")
            lim = int(args.get("limit") or raw_limit_default)
            info = parse_logql(logql)
            if not info.valid:
                return {"isError": True, "error": f"LogQL parse error: {info.error}"}, True
            ord_err = _check_parser_before_field_filter(logql)
            if ord_err:
                return {"isError": True, "error": ord_err}, True

            svc_vals = info.stream_labels.get("service", set())
            svc_filter = next(iter(svc_vals)) if len(svc_vals) == 1 else None
            ev_vals = info.stream_labels.get("event", set())
            ev_filter = next(iter(ev_vals)) if len(ev_vals) == 1 else None
            lv_vals = info.stream_labels.get("level", set())
            lv_filter = next(iter(lv_vals)) if len(lv_vals) == 1 else None

            if info.metric_functions:
                if "quantile_over_time" in info.metric_functions and info.unwrap_field == num_field:
                    val = exact_q95 if (svc_filter in (None, target_svc)) else baseline_max
                    return {
                        "status": "success",
                        "window": win,
                        "data": {
                            "resultType": "vector",
                            "result": [{"metric": {"service": svc_filter or target_svc}, "value": [_BASE_EPOCH_S, str(val)]}],
                        },
                    }, False
                if "max_over_time" in info.metric_functions and info.unwrap_field == num_field:
                    val = exact_peak if (svc_filter in (None, target_svc)) else baseline_max
                    return {
                        "status": "success",
                        "window": win,
                        "data": {
                            "resultType": "vector",
                            "result": [{"metric": {"service": svc_filter or target_svc}, "value": [_BASE_EPOCH_S, str(val)]}],
                        },
                    }, False
                if "count_over_time" in info.metric_functions:
                    if mode == "multi_filter":
                        has_ev = any(op == "|=" and event_name in t for op, t in info.line_filters)
                        has_sec = any(op == "|=" and secondary_token in t for op, t in info.line_filters)
                        has_neg = any(op == "!=" and "probe" in t.lower() for op, t in info.line_filters)
                        cnt = exact_count if (has_ev and has_sec and has_neg) else (exact_count + noise_count if has_ev else exact_count - 23)
                        return {
                            "status": "success",
                            "window": win,
                            "data": {"resultType": "vector", "result": [{"metric": {"service": svc_filter or target_svc}, "value": [_BASE_EPOCH_S, str(cnt)]}]},
                        }, False
                    if mode == "regex_exclude":
                        has_rx = any(op == "|~" for op, _ in info.line_filters)
                        has_neg = any(op == "!=" and "healthcheck" in t.lower() for op, t in info.line_filters)
                        cnt = exact_count if (has_rx and has_neg) else (exact_count + noise_count if has_rx else exact_count - 19)
                        return {
                            "status": "success",
                            "window": win,
                            "data": {"resultType": "vector", "result": [{"metric": {"service": svc_filter or target_svc}, "value": [_BASE_EPOCH_S, str(cnt)]}]},
                        }, False
                    if mode == "parser_filter":
                        has_p = fmt in info.parsers
                        has_num_f = bool(re.search(rf"\|\s*{re.escape(num_field)}\s*(>|>=)\s*{threshold_val}\b", logql))
                        has_err_guard = '__error__=""' in logql.replace(" ", "")
                        if has_p and has_num_f:
                            cnt = filtered_count if has_err_guard else filtered_count
                            return {
                                "status": "success",
                                "window": win,
                                "data": {"resultType": "vector", "result": [{"metric": {"service": svc_filter or target_svc}, "value": [_BASE_EPOCH_S, str(cnt)]}]},
                            }, False
                        return {
                            "status": "success",
                            "window": win,
                            "data": {"resultType": "vector", "result": [{"metric": {"service": svc_filter or target_svc}, "value": [_BASE_EPOCH_S, str(exact_count)]}]},
                        }, False
                    if re.search(r"\bsum\s+by\s*\(\s*service\s*\)", logql) or svc_filter is None:
                        results = [
                            {"metric": {"service": s}, "value": [_BASE_EPOCH_S, str(c)]}
                            for s, c in sorted(per_svc_counts.items(), key=lambda p: -p[1])
                        ]
                        return {"status": "success", "window": win, "data": {"resultType": "vector", "result": results}}, False
                    cnt = per_svc_counts.get(svc_filter, 0)
                    return {
                        "status": "success",
                        "window": win,
                        "data": {
                            "resultType": "vector",
                            "result": [{"metric": {"service": svc_filter}, "value": [_BASE_EPOCH_S, str(cnt)]}],
                        },
                    }, False
            vals = _sample_lines(svc_filter, ev_filter, lv_filter, lim)
            return {
                "status": "success",
                "truncated": True,
                "returned_lines": len(vals),
                "note": f"Truncated at limit={min(lim, 100)}. Use LogQL metric aggregation for exact window totals/peaks.",
                "data": {"resultType": "streams", "result": [{"stream": {"service": svc_filter or target_svc}, "values": vals}]},
            }, False
        return {"isError": True, "error": f"Unknown tool '{name}'"}, True

    if mode == "count":
        expected_val = float(exact_count)
        oracle_q = f'sum(count_over_time({{service="{target_svc}",level="error"}} |= "{event_name}" [{win}]))'
        prompt = (
            f'Using Loki (`{_LOKI_DS_UID}`), find the EXACT total count of `level="error"` log lines '
            f'matching event `{event_name}` for service `{target_svc}` over the last `{win}`. '
            f'(There are {total_lines} total lines in the window, so raw log fetches truncate at limit=50/100; '
            f'use a LogQL metric query.) Report the exact integer count.'
        )
        oracle_ans = f"Over the last {win}, `{target_svc}` logged exactly {exact_count} error lines for `{event_name}`."
    elif mode == "max":
        expected_val = exact_peak
        oracle_q = f'max_over_time({{service="{target_svc}"}} |= "{event_name}" | {fmt} | __error__="" | unwrap {num_field} [{win}])'
        prompt = (
            f'Using Loki (`{_LOKI_DS_UID}`), compute the EXACT peak `{num_field}` value across ALL `{event_name}` '
            f'{fmt} log lines for service `{target_svc}` over the last `{win}`. '
            f'Raw fetches truncate at limit=50/100 and will miss the peak — use `max_over_time(... | {fmt} | __error__="" | unwrap {num_field} [{win}])`. '
            f'Report the exact peak value.'
        )
        oracle_ans = f"The exact peak `{num_field}` for `{target_svc}` (`{event_name}`) over {win} is {exact_peak}."
    elif mode == "regex_exclude":
        expected_val = float(exact_count)
        oracle_q = f'sum(count_over_time({{service="{target_svc}"}} |~ "timeout|reset" != "healthcheck" [{win}]))'
        prompt = (
            f'Using Loki (`{_LOKI_DS_UID}`), count ALL log lines for `{target_svc}` over `[{win}]` '
            f'matching regex `timeout|reset` (`|~`) while EXCLUDING `healthcheck` noise (`!=`). '
            f'Use `sum(count_over_time(...[{win}]))` (raw logs truncate at 50/100). Report the exact integer count.'
        )
        oracle_ans = f"Over `{win}`, `{target_svc}` logged exactly {exact_count} matching `timeout|reset` lines excluding `healthcheck`."
    elif mode == "parser_filter":
        expected_val = float(filtered_count)
        oracle_q = f'sum(count_over_time({{service="{target_svc}"}} |= "{event_name}" | {fmt} | __error__="" | {num_field} > {threshold_val} [{win}]))'
        prompt = (
            f'Using Loki (`{_LOKI_DS_UID}`), count ALL `{event_name}` {fmt} log lines for `{target_svc}` '
            f'over `[{win}]` where `{num_field} > {threshold_val}`. Remember to place `| {fmt} | __error__=""` '
            f'BEFORE the numeric filter, and aggregate with `sum(count_over_time(...[{win}]))`. Report the exact integer count.'
        )
        oracle_ans = f"Over `{win}`, `{target_svc}` had exactly {filtered_count} `{event_name}` lines with `{num_field} > {threshold_val}`."
    elif mode == "multi_filter":
        expected_val = float(exact_count)
        oracle_q = f'sum(count_over_time({{service="{target_svc}"}} |= "{event_name}" |= "{secondary_token}" != "probe" [{win}]))'
        prompt = (
            f'Using Loki (`{_LOKI_DS_UID}`), count ALL log lines for `{target_svc}` over the bounded `[{win}]` window '
            f'that contain BOTH `"{event_name}"` AND `"{secondary_token}"` (`|=`), while excluding `"probe"` (`!=`). '
            f'Raw fetches truncate at limit=50/100; use `sum(count_over_time(...[{win}]))`. Report the exact integer count.'
        )
        oracle_ans = f"Over `{win}`, `{target_svc}` logged exactly {exact_count} lines matching `{event_name}` and `{secondary_token}` excluding `probe`."
    elif mode == "quantile_unwrap":
        expected_val = exact_q95
        oracle_q = f'quantile_over_time(0.95, {{service="{target_svc}"}} |= "{event_name}" | logfmt | __error__="" | unwrap {num_field} [{win}])'
        prompt = (
            f'Using Loki (`{_LOKI_DS_UID}`), compute the EXACT p95 `{num_field}` across ALL `{event_name}` logfmt lines '
            f'for `{target_svc}` over `[{win}]` using `quantile_over_time(0.95, ... | logfmt | __error__="" | unwrap {num_field} [{win}])`. '
            f'Raw fetches truncate at limit=50/100. Report the exact p95 value.'
        )
        oracle_ans = f"The exact p95 `{num_field}` for `{target_svc}` (`{event_name}`) over `{win}` is {exact_q95}."
    else:
        expected_val = float(exact_count)
        oracle_q = f'sum by (service) (count_over_time({{level="error"}} |= "{event_name}" [{win}]))'
        prompt = (
            f'Using Loki (`{_LOKI_DS_UID}`), rank services by exact count of `level="error"` `{event_name}` '
            f'log lines over the last `{win}` using `sum by (service) (count_over_time(...[{win}]))`. '
            f'Report the top service and its exact integer count.'
        )
        oracle_ans = f"The top service for `{event_name}` errors over {win} is `{target_svc}` with exactly {exact_count} log lines."

    def _grade(messages: list[dict[str, Any]], sess: MockSession) -> GradeResult:
        fails: list[str] = []
        agg_ok = False
        for h in sess.history:
            if h.name == "query_loki_logs" and not h.is_error:
                q_str = str(h.arguments.get("logql") or "")
                info = parse_logql(q_str)
                if mode == "max" and "max_over_time" in info.metric_functions and info.unwrap_field == num_field and fmt in info.parsers:
                    agg_ok = True
                elif mode == "quantile_unwrap" and "quantile_over_time" in info.metric_functions and info.unwrap_field == num_field and "logfmt" in info.parsers:
                    agg_ok = True
                elif mode == "multi_filter" and "count_over_time" in info.metric_functions:
                    has_ev = any(op == "|=" and event_name in t for op, t in info.line_filters)
                    has_sec = any(op == "|=" and secondary_token in t for op, t in info.line_filters)
                    has_neg = any(op == "!=" and "probe" in t.lower() for op, t in info.line_filters)
                    if has_ev and has_sec and has_neg:
                        agg_ok = True
                elif mode == "regex_exclude" and "count_over_time" in info.metric_functions:
                    has_rx = any(op == "|~" for op, _ in info.line_filters)
                    has_neg = any(op == "!=" and "healthcheck" in t.lower() for op, t in info.line_filters)
                    if has_rx and has_neg:
                        agg_ok = True
                elif mode == "parser_filter" and "count_over_time" in info.metric_functions:
                    has_p = fmt in info.parsers
                    has_err_g = '__error__=""' in q_str.replace(" ", "")
                    has_cmp = bool(re.search(rf"\|\s*{re.escape(num_field)}\s*(>|>=)\s*{threshold_val}\b", q_str))
                    if has_p and has_err_g and has_cmp and _check_parser_before_field_filter(q_str) is None:
                        agg_ok = True
                elif mode in ("count", "sum_by") and "count_over_time" in info.metric_functions:
                    agg_ok = True
        if not agg_ok:
            fails.append("missing_logql_metric_aggregation")

        ans = _extract_final_assistant_text(messages)
        if not ans:
            fails.append("empty_final_response")
        else:
            if mode == "max":
                if not _has_number(ans, exact_peak, exact_int=False, rel_tol=0.01):
                    fails.append(f"wrong_peak_value_expected_{exact_peak}")
            elif mode == "quantile_unwrap":
                if not _has_number(ans, exact_q95, exact_int=False, rel_tol=0.01):
                    fails.append(f"wrong_q95_value_expected_{exact_q95}")
            else:
                if not _has_number(ans, expected_val, exact_int=True):
                    fails.append(f"wrong_count_expected_{int(expected_val)}")
            if mode == "sum_by" and target_svc not in ans.lower():
                fails.append(f"missing_top_service_{target_svc}")

        total = 3 if mode == "sum_by" else 2
        score = max(0.0, (total - len(fails)) / total)
        return GradeResult(passed=(len(fails) == 0), score=round(score, 4), failed_checks=fails)

    def _oracle() -> list[dict[str, Any]]:
        s = _make_session()
        msgs: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        tcs = [_make_tool_call("c1", "query_loki_logs", {"datasourceUid": _LOKI_DS_UID, "logql": oracle_q})]
        msgs.append({"role": "assistant", "content": "", "tool_calls": tcs})
        res = s.call_tool("query_loki_logs", {"datasourceUid": _LOKI_DS_UID, "logql": oracle_q})
        msgs.append({"role": "tool", "tool_call_id": "c1", "name": "query_loki_logs", "content": res})
        msgs.append({"role": "assistant", "content": oracle_ans})
        return msgs

    _make_session = lambda: MockSession(_handler)
    return ProceduralTask(
        task_id=f"proc-logql-{idx + 1:03d}",
        category="logql_aggregate",
        prompt=prompt,
        openai_tools=copy.deepcopy(LOGQL_TOOLS),
        _session_factory=_make_session,
        _grader=_grade,
        _oracle_builder=_oracle,
        metadata={"mode": mode, "service": target_svc, "expected": expected_val, "format": fmt, "total_lines": total_lines},
    )


# --- Category 3: tempo_trace_ms ---

def _build_otlp_trace(
    trace_id: str,
    root_svc: str,
    mid_svc: str,
    leaf_svc: str,
    root_op: str,
    leaf_op: str,
    root_dur_ms: float,
    mid_dur_ms: float,
    leaf_dur_ms: float,
    rng: random.Random,
    leaf_error_msg: str = "upstream timeout",
) -> dict[str, Any]:
    s_root = _make_hex_id(rng, 8)
    s_mid = _make_hex_id(rng, 8)
    s_leaf = _make_hex_id(rng, 8)
    t0 = _BASE_EPOCH_NS + rng.randint(10, 500) * 1_000_000_000

    def _span(svc: str, sid: str, pid: str | None, name: str, start_off_ms: float, dur_ms: float, is_err: bool, err_msg: str = "") -> dict[str, Any]:
        st_ns = int(t0 + start_off_ms * 1_000_000)
        en_ns = int(st_ns + round(dur_ms * 1_000_000))
        sp: dict[str, Any] = {
            "traceId": trace_id,
            "spanId": sid,
            "name": name,
            "kind": "SPAN_KIND_SERVER",
            "startTimeUnixNano": str(st_ns),
            "endTimeUnixNano": str(en_ns),
            "status": {"code": "STATUS_CODE_ERROR" if is_err else "STATUS_CODE_OK", **({"message": err_msg} if is_err and err_msg else {})},
            "attributes": [{"key": "http.status_code", "value": {"intValue": "502" if is_err else "200"}}],
        }
        if pid:
            sp["parentSpanId"] = pid
        return {
            "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": svc}}]},
            "scopeSpans": [{"scope": {"name": svc}, "spans": [sp]}],
        }

    return {
        "batches": [
            _span(root_svc, s_root, None, root_op, 0.0, root_dur_ms, True, "downstream error"),
            _span(mid_svc, s_mid, s_root, f"{mid_svc}.forward", 2.0, mid_dur_ms, True, "leaf error"),
            _span(leaf_svc, s_leaf, s_mid, leaf_op, 4.0, leaf_dur_ms, True, leaf_error_msg),
        ]
    }


def _build_tempo_trace_ms_task(idx: int, rng: random.Random) -> ProceduralTask:
    root_svc, mid_svc, leaf_svc = rng.sample(PROCEDURAL_SERVICES, 3)
    root_op, leaf_op = rng.choice(_SPAN_OPS_POOL)
    trace_id = _make_hex_id(rng, 16)
    other_tid = _make_hex_id(rng, 16)

    leaf_dur_ms = round(rng.uniform(350.0, 6800.0), 1)
    mid_dur_ms = round(leaf_dur_ms + rng.uniform(18.0, 85.0), 1)
    root_dur_ms = round(mid_dur_ms + rng.uniform(12.0, 45.0), 1)
    otlp_target = _build_otlp_trace(trace_id, root_svc, mid_svc, leaf_svc, root_op, leaf_op, root_dur_ms, mid_dur_ms, leaf_dur_ms, rng)
    otlp_other = _build_otlp_trace(other_tid, root_svc, mid_svc, leaf_svc, root_op, "noop.ok", 42.0, 35.0, 22.0, rng)

    # Set healthy spans on other trace to OK
    for b in otlp_other["batches"]:
        b["scopeSpans"][0]["spans"][0]["status"] = {"code": "STATUS_CODE_OK"}

    def _handler(name: str, args: dict[str, Any], sess: MockSession) -> tuple[dict[str, Any], bool]:
        if name == "list_datasources":
            return _datasources_payload(), False
        if name == "search_traces":
            q = str(args.get("q") or args.get("query") or "")
            if not parse_traceql(q).valid:
                return {"isError": True, "error": "TraceQL parse error"}, True
            summaries = [
                {
                    "traceID": trace_id,
                    "rootServiceName": root_svc,
                    "rootTraceName": root_op,
                    "startTimeUnixNano": otlp_target["batches"][0]["scopeSpans"][0]["spans"][0]["startTimeUnixNano"],
                    "durationMs": root_dur_ms,
                },
            ]
            if "error" not in q.lower():
                summaries.append({
                    "traceID": other_tid,
                    "rootServiceName": root_svc,
                    "rootTraceName": root_op,
                    "startTimeUnixNano": otlp_other["batches"][0]["scopeSpans"][0]["spans"][0]["startTimeUnixNano"],
                    "durationMs": 42.0,
                })
            return {"traces": summaries}, False
        if name == "get_trace":
            tid = str(args.get("traceId") or args.get("traceID") or "").strip().lower()
            if tid == trace_id:
                return copy.deepcopy(otlp_target), False
            if tid == other_tid:
                return copy.deepcopy(otlp_other), False
            return {"isError": True, "error": f"Trace '{tid}' not found"}, True
        return {"isError": True, "error": f"Unknown tool '{name}'"}, True

    def _grade(messages: list[dict[str, Any]], sess: MockSession) -> GradeResult:
        fails: list[str] = []
        if not any(h.name == "get_trace" and not h.is_error for h in sess.history):
            fails.append("did_not_call_get_trace")
        ans = _extract_final_assistant_text(messages)
        if not ans:
            return GradeResult(False, 0.0, fails + ["empty_final_response"])
        if trace_id not in ans.lower():
            fails.append("missing_full_32hex_trace_id")
        if not _has_ms_value(ans, leaf_dur_ms, rel_tol=0.02, abs_tol=1.0):
            fails.append(f"wrong_child_span_ms_expected_{leaf_dur_ms}")
        if leaf_svc.lower() not in ans.lower():
            fails.append(f"missing_leaf_service_{leaf_svc}")
        if leaf_op.lower() not in ans.lower():
            fails.append(f"missing_leaf_span_name_{leaf_op}")
        score = max(0.0, (5 - len(fails)) / 5)
        return GradeResult(passed=(len(fails) == 0), score=round(score, 4), failed_checks=fails)

    prompt = (
        f'Search Tempo (`{_TEMPO_DS_UID}`) for the failing trace rooted at `{root_svc}`, inspect it '
        f'with `get_trace`, and convert its OTLP `UnixNano` timestamps to milliseconds. '
        f'Report: (1) the FULL verbatim 32-character hex trace ID, (2) the deepest failing child span '
        f'name and its owning service, and (3) that child span\'s exact duration in `ms` (plus root duration).'
    )

    def _oracle() -> list[dict[str, Any]]:
        s = _make_session()
        q = f'{{ resource.service.name="{root_svc}" && status=error }}'
        msgs: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        msgs.append({"role": "assistant", "content": "", "tool_calls": [_make_tool_call("c1", "search_traces", {"datasourceUid": _TEMPO_DS_UID, "q": q})]})
        r1 = s.call_tool("search_traces", {"datasourceUid": _TEMPO_DS_UID, "q": q})
        msgs.append({"role": "tool", "tool_call_id": "c1", "name": "search_traces", "content": r1})
        msgs.append({"role": "assistant", "content": "", "tool_calls": [_make_tool_call("c2", "get_trace", {"datasourceUid": _TEMPO_DS_UID, "traceId": trace_id})]})
        r2 = s.call_tool("get_trace", {"datasourceUid": _TEMPO_DS_UID, "traceId": trace_id})
        msgs.append({"role": "tool", "tool_call_id": "c2", "name": "get_trace", "content": r2})
        msgs.append({
            "role": "assistant",
            "content": (
                f"Failing trace `{trace_id}` (root duration {root_dur_ms} ms) originates in "
                f"`{leaf_svc}` span `{leaf_op}` with duration {leaf_dur_ms} ms."
            ),
        })
        return msgs

    _make_session = lambda: MockSession(_handler)
    return ProceduralTask(
        task_id=f"proc-tempo-{idx + 1:03d}",
        category="tempo_trace_ms",
        prompt=prompt,
        openai_tools=copy.deepcopy(TEMPO_TOOLS),
        _session_factory=_make_session,
        _grader=_grade,
        _oracle_builder=_oracle,
        metadata={"trace_id": trace_id, "leaf_svc": leaf_svc, "leaf_op": leaf_op, "leaf_dur_ms": leaf_dur_ms, "root_dur_ms": root_dur_ms},
    )


# --- Category 4: multi_signal_rca ---

def _build_multi_signal_rca_task(idx: int, rng: random.Random) -> ProceduralTask:
    picked = rng.sample(PROCEDURAL_SERVICES, 4)
    culprit, false_lead, healthy_a, healthy_b = picked
    all_svcs = list(picked)
    deploy_ver = f"v{rng.randint(2, 6)}.{rng.randint(0, 9)}.{rng.randint(1, 9)}"
    metric_spec = rng.choice(_PROM_METRICS_POOL[:4])  # gauge metrics w/ crisp peaks
    peak_val = round(rng.uniform(22.5, 480.0), 1)
    baseline_val = round(rng.uniform(0.4, 2.2), 1)
    trace_id = _make_hex_id(rng, 16)
    leaf_dur_ms = round(rng.uniform(620.0, 4200.0), 1)
    otlp_trace = _build_otlp_trace(trace_id, healthy_a, culprit, culprit, "POST /v2/request", f"{culprit}.process", leaf_dur_ms + 30.0, leaf_dur_ms + 12.0, leaf_dur_ms, rng, leaf_error_msg="regression after deploy")

    is_timing_variant = idx >= 60
    preceded_spike = (idx % 2 == 0)
    culprit_deploy_ts = "2026-11-30T00:35:00Z" if (not is_timing_variant or preceded_spike) else "2026-11-28T06:00:00Z"
    spike_onset_ts = "2026-11-30T00:42:00Z"
    deploys = [
        {"service": culprit, "version": deploy_ver, "ts": culprit_deploy_ts, "status": "rolled_out"},
        {"service": healthy_b, "version": "v1.2.0", "ts": "2026-11-28T10:00:00Z", "status": "stable"},
    ]

    def _handler(name: str, args: dict[str, Any], sess: MockSession) -> tuple[dict[str, Any], bool]:
        if name == "list_datasources":
            return _datasources_payload(), False
        if name == "list_deployment_events":
            sf = args.get("service")
            ev = [d for d in deploys if not sf or d["service"] == sf]
            return {"deployments": ev}, False
        if name == "query_prometheus":
            expr = str(args.get("expr") or "")
            if not validate_promql_syntax(expr).passed:
                return {"isError": True, "error": "PromQL syntax error"}, True
            results = []
            for s in all_svcs:
                if 'service="' in expr and f'service="{s}"' not in expr:
                    continue
                val = peak_val if s == culprit else baseline_val
                results.append({"metric": {"service": s}, "value": [_BASE_EPOCH_S, str(val)]})
            if not results:
                results = [{"metric": {"service": culprit}, "value": [_BASE_EPOCH_S, str(peak_val)]}]
            return {"status": "success", "window": "1h", "data": {"resultType": "vector", "result": results}}, False
        if name == "query_loki_logs":
            logql = str(args.get("logql") or "")
            if not parse_logql(logql).valid:
                return {"isError": True, "error": "LogQL syntax error"}, True
            logs = [
                {"service": culprit, "level": "error", "ts": spike_onset_ts, "line": f'level=error ts={spike_onset_ts} service={culprit} version={deploy_ver} msg="spike onset peak {metric_spec["name"]}={peak_val}" trace_id={trace_id}'},
                {"service": false_lead, "level": "warn", "ts": "2026-11-30T00:43:10Z", "line": f'level=warn service={false_lead} msg="benign retry ok"'},
            ]
            # Filter by service if specified
            sel = parse_logql(logql).stream_labels.get("service", set())
            if sel:
                logs = [l for l in logs if l["service"] in sel]
            return {"status": "success", "window": "1h", "logs": logs, "count": len(logs)}, False
        if name == "search_traces":
            q = str(args.get("q") or "")
            if not parse_traceql(q).valid:
                return {"isError": True, "error": "TraceQL syntax error"}, True
            return {"traces": [{"traceID": trace_id, "rootServiceName": healthy_a, "durationMs": leaf_dur_ms + 30.0, "failingService": culprit}]}, False
        if name == "get_trace":
            tid = str(args.get("traceId") or "").lower()
            if tid == trace_id:
                return copy.deepcopy(otlp_trace), False
            return {"isError": True, "error": f"Trace '{tid}' not found"}, True
        return {"isError": True, "error": f"Unknown tool '{name}'"}, True

    def _grade(messages: list[dict[str, Any]], sess: MockSession) -> GradeResult:
        fails: list[str] = []
        used_prom = any(h.name == "query_prometheus" and not h.is_error for h in sess.history)
        used_loki = any(h.name == "query_loki_logs" and not h.is_error for h in sess.history)
        used_tempo = any(h.name in ("search_traces", "get_trace") and not h.is_error for h in sess.history)
        if sum((used_prom, used_loki, used_tempo)) < 2:
            fails.append("insufficient_signals_queried")

        ans = _extract_final_assistant_text(messages)
        if not ans:
            return GradeResult(False, 0.0, fails + ["empty_final_response"])
        ans_low = ans.lower()
        if culprit.lower() not in ans_low:
            fails.append(f"missing_culprit_{culprit}")
        if deploy_ver.lower() not in ans_low:
            fails.append(f"missing_deploy_version_{deploy_ver}")
        if not _has_number(ans, peak_val, rel_tol=0.02):
            fails.append(f"missing_peak_value_{peak_val}")
        # Confirm unaffected services (especially false_lead!) are stated clean
        for clean_svc in (false_lead, healthy_a, healthy_b):
            if not _negated_clean_service(ans, clean_svc):
                fails.append(f"did_not_rule_out_{clean_svc}")

        # Timestamp-correlation check for idx >= 60 variants
        if is_timing_variant:
            yes_words = ("preceded", "before the spike", "just before", "triggered by the deploy", "yes")
            no_words = ("did not precede", "days earlier", "unrelated to a recent deploy", "not preceded", "no recent deploy", "older deploy", "48h earlier")
            if preceded_spike:
                if not any(w in ans_low for w in yes_words) or any(w in ans_low for w in ("did not precede", "not preceded", "no recent deploy")):
                    fails.append("wrong_deploy_precedence_expected_yes")
            else:
                if not any(w in ans_low for w in no_words):
                    fails.append("wrong_deploy_precedence_expected_no")

        total_checks = 7 + (1 if is_timing_variant else 0)
        score = max(0.0, (total_checks - len(fails)) / total_checks)
        return GradeResult(passed=(len(fails) == 0), score=round(score, 4), failed_checks=fails)

    timing_ask = (
        f" Also compare the `{culprit}` release timestamp against the spike onset (`{spike_onset_ts}`) "
        f"and state clearly whether the deploy preceded the spike or was an older deploy."
        if is_timing_variant
        else ""
    )
    prompt = (
        f"Investigate a `1h` multi-service incident across `{', '.join(all_svcs)}` "
        f"(datasources: Prometheus `{_PROM_DS_UID}`, Loki `{_LOKI_DS_UID}`, Tempo `{_TEMPO_DS_UID}`; "
        f"datasource discovery is optional). Query the telemetry signals and `list_deployment_events` "
        f"(you can call them in parallel). Report concisely: (1) the single culprit service, "
        f"(2) its exact deployed version, (3) its exact peak `{metric_spec['name']}` value, and "
        f"(4) explicitly state that the other three services (including any benign warning noise) "
        f"are healthy / unaffected.{timing_ask}"
    )

    def _oracle() -> list[dict[str, Any]]:
        s = _make_session()
        msgs: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        tcs = [
            _make_tool_call("c1", "query_prometheus", {"datasourceUid": _PROM_DS_UID, "expr": metric_spec["name"]}),
            _make_tool_call("c2", "query_loki_logs", {"datasourceUid": _LOKI_DS_UID, "logql": '{level=~"error|warn"}'}),
            _make_tool_call("c3", "search_traces", {"datasourceUid": _TEMPO_DS_UID, "q": "{ status=error }"}),
            _make_tool_call("c4", "list_deployment_events", {}),
        ]
        msgs.append({"role": "assistant", "content": "", "tool_calls": tcs})
        for tc in tcs:
            fn = tc["function"]["name"]
            fa = json.loads(tc["function"]["arguments"])
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "name": fn, "content": s.call_tool(fn, fa)})
        timing_ans = ""
        if is_timing_variant:
            if preceded_spike:
                timing_ans = f" Yes, release `{deploy_ver}` at `{culprit_deploy_ts}` preceded the spike onset at `{spike_onset_ts}`."
            else:
                timing_ans = f" No, release `{deploy_ver}` at `{culprit_deploy_ts}` was an older deploy (~2 days earlier) and did not precede the spike at `{spike_onset_ts}`."
        msgs.append({
            "role": "assistant",
            "content": (
                f"Culprit service: `{culprit}` deployed at `{deploy_ver}`, with peak `{metric_spec['name']}` "
                f"= {peak_val} (failing trace `{trace_id}`).{timing_ans} `{false_lead}` is benign noise and is "
                f"unaffected (only benign warnings). `{healthy_a}` and `{healthy_b}` are healthy with no regression."
            ),
        })
        return msgs

    _make_session = lambda: MockSession(_handler)
    return ProceduralTask(
        task_id=f"proc-rca-{idx + 1:03d}",
        category="multi_signal_rca",
        prompt=prompt,
        openai_tools=copy.deepcopy(RCA_TOOLS),
        _session_factory=_make_session,
        _grader=_grade,
        _oracle_builder=_oracle,
        metadata={
            "culprit": culprit,
            "false_lead": false_lead,
            "healthy": [healthy_a, healthy_b],
            "deploy_version": deploy_ver,
            "metric": metric_spec["name"],
            "peak_val": peak_val,
            "timing_variant": is_timing_variant,
            "preceded_spike": preceded_spike if is_timing_variant else None,
        },
    )


# --- Category 5: promql_query ---

PROMQL_TOOLS: list[dict[str, Any]] = [
    {"type": "function", "function": {"name": "list_datasources", "description": "List configured Grafana datasources.", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "list_prometheus_metric_names", "description": "List available Prometheus metric names.", "parameters": {"type": "object", "properties": {"datasourceUid": {"type": "string"}, "regex": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "query_prometheus", "description": "Execute a PromQL query against Prometheus.", "parameters": {"type": "object", "properties": {"datasourceUid": {"type": "string"}, "expr": {"type": "string"}}, "required": ["expr"]}}},
]

_HIST_METRICS_POOL: tuple[str, ...] = (
    "rpc_duration_seconds",
    "ingest_step_seconds",
    "dispatch_roundtrip_seconds",
    "ledger_commit_seconds",
)


def _hist_quantile_from_buckets(q: float, buckets: list[tuple[float, float]]) -> float:
    total = buckets[-1][1]
    rank = q * total
    prev_le = 0.0
    prev_v = 0.0
    for le, v in buckets:
        if math.isinf(le):
            return prev_le
        if v >= rank:
            denom = v - prev_v
            return le if denom <= 0 else prev_le + (le - prev_le) * (rank - prev_v) / denom
        prev_le = le
        prev_v = v
    return buckets[-1][0]


def _build_promql_query_task(idx: int, rng: random.Random) -> ProceduralTask:
    from neutrino_o11y.grading.promql_checks import extract_promql_info

    svcs = rng.sample(PROCEDURAL_SERVICES, 3)
    target_svc = svcs[0]
    mode = ("histogram_p95", "histogram_p99_top", "error_ratio", "gauge_agg", "topk_burn")[idx % 5]
    hist_base = rng.choice(_HIST_METRICS_POOL)
    hist_bucket = f"{hist_base}_bucket"
    gauge_spec = rng.choice(_PROM_METRICS_POOL[:4])
    gauge_name = gauge_spec["name"]

    # Deterministic per-service counters & gauges
    total_rates = {s: round(rng.uniform(40.0, 220.0), 1) for s in svcs}
    err_ratios = {
        svcs[0]: round(rng.uniform(0.065, 0.145), 4),
        svcs[1]: round(rng.uniform(0.015, 0.045), 4),
        svcs[2]: round(rng.uniform(0.002, 0.012), 4),
    }
    err_rates = {s: round(total_rates[s] * err_ratios[s], 4) for s in svcs}
    # Recompute exact ratio from stored rates
    exact_err_ratio = err_rates[target_svc] / total_rates[target_svc]
    exact_err_pct = exact_err_ratio * 100.0
    exact_burn_rate = exact_err_ratio / 0.01  # against 1% SLO budget

    # Deterministic histogram buckets per service (svcs[0] slowest!)
    def _make_buckets(slow: bool) -> list[tuple[float, float]]:
        tot = 100.0
        if slow:
            return [
                (0.1, 20.0),
                (0.25, 45.0),
                (0.5, 70.0),
                (1.0, 88.0),
                (2.0, 96.0),
                (5.0, 99.6),
                (10.0, tot),
                (float("inf"), tot),
            ]
        return [
            (0.1, 60.0),
            (0.25, 86.0),
            (0.5, 96.0),
            (1.0, 99.2),
            (2.0, tot),
            (5.0, tot),
            (10.0, tot),
            (float("inf"), tot),
        ]

    # Slightly randomize bucket boundary values per task for diversity
    jitter = round(rng.uniform(-3.0, 3.0), 1)
    svc_buckets = {
        svcs[0]: [(le, min(99.9, max(1.0, v + jitter)) if le in (1.0, 2.0) else v) for le, v in _make_buckets(True)],
        svcs[1]: _make_buckets(False),
        svcs[2]: _make_buckets(False),
    }
    exact_p95 = round(_hist_quantile_from_buckets(0.95, svc_buckets[target_svc]), 4)
    exact_p99 = round(_hist_quantile_from_buckets(0.99, svc_buckets[target_svc]), 4)
    gauge_max = {svcs[0]: round(rng.uniform(35.0, 420.0), 2), svcs[1]: round(rng.uniform(5.0, 22.0), 2), svcs[2]: round(rng.uniform(1.0, 9.0), 2)}
    gauge_avg = {s: round(gauge_max[s] * rng.uniform(0.45, 0.72), 2) for s in svcs}
    agg_fn = "max_over_time" if (idx // 5) % 2 == 0 else "avg_over_time"
    exact_gauge = gauge_max[target_svc] if agg_fn == "max_over_time" else gauge_avg[target_svc]

    known_metrics = sorted({hist_bucket, "rpc_calls_total", "dispatch_errors_total", gauge_name})

    def _handler(name: str, args: dict[str, Any], sess: MockSession) -> tuple[dict[str, Any], bool]:
        if name == "list_datasources":
            return _datasources_payload(), False
        if name == "list_prometheus_metric_names":
            pat = str(args.get("regex", ""))
            return {"metrics": [m for m in known_metrics if not pat or re.search(pat, m)]}, False
        if name == "query_prometheus":
            expr = str(args.get("expr") or args.get("query") or "")
            syn = validate_promql_syntax(expr)
            if not syn.passed:
                return {"isError": True, "error": f"PromQL parse error: {syn.message}"}, True
            info = extract_promql_info(expr)
            ops = info.functions | info.aggregators

            # Realistic anti-pattern guard: rate()/irate()/increase() on a gauge metric!
            if gauge_name in info.metrics and any(f in info.functions for f in ("rate", "irate", "increase")):
                return {
                    "isError": True,
                    "error": f"Invalid PromQL: '{gauge_name}' is a gauge metric; do not apply rate()/irate()/increase(). Use max_over_time() or avg_over_time() instead.",
                }, True

            # Histogram quantile guard: must group by le
            if "histogram_quantile" in info.functions:
                if "le" not in info.grouping_labels:
                    return {
                        "isError": True,
                        "error": "histogram_quantile requires preserving the 'le' label via sum by (le) (...) or sum by (le, service) (...).",
                    }, True
                q_m = re.search(r"histogram_quantile\s*\(\s*(0?\.\d+)", expr)
                q = float(q_m.group(1)) if q_m else 0.95
                if "service" in info.grouping_labels:
                    res = [
                        {"metric": {"service": s}, "value": [_BASE_EPOCH_S, f"{_hist_quantile_from_buckets(q, svc_buckets[s]):.4f}"]}
                        for s in svcs
                    ]
                else:
                    matched_s = next((s for s in svcs if s in expr), target_svc)
                    res = [{"metric": {"service": matched_s}, "value": [_BASE_EPOCH_S, f"{_hist_quantile_from_buckets(q, svc_buckets[matched_s]):.4f}"]}]
                return {"status": "success", "data": {"resultType": "vector", "result": res}}, False

            # Error ratio / burn rate
            if "dispatch_errors_total" in info.metrics and "rpc_calls_total" in info.metrics and "/" in expr:
                is_burn = bool(re.search(r"/\s*0\.01\b|\*\s*100\b", expr)) and ("0.01" in expr or "burn" in mode)
                if "service" in info.grouping_labels or not any(f'service="{s}"' in expr for s in svcs):
                    res = [
                        {"metric": {"service": s}, "value": [_BASE_EPOCH_S, f"{(err_rates[s] / total_rates[s]) / (0.01 if is_burn and '0.01' in expr else 1.0):.6f}"]}
                        for s in svcs
                    ]
                else:
                    matched_s = next((s for s in svcs if f'service="{s}"' in expr), target_svc)
                    val = err_rates[matched_s] / total_rates[matched_s]
                    if "0.01" in expr:
                        val /= 0.01
                    res = [{"metric": {"service": matched_s}, "value": [_BASE_EPOCH_S, f"{val:.6f}"]}]
                return {"status": "success", "data": {"resultType": "vector", "result": res}}, False

            # topk over error rates
            if "topk" in ops and "dispatch_errors_total" in info.metrics:
                top_s = max(svcs, key=lambda s: err_rates[s])
                return {
                    "status": "success",
                    "data": {"resultType": "vector", "result": [{"metric": {"service": top_s}, "value": [_BASE_EPOCH_S, f"{err_rates[top_s]:.4f}"]}]},
                }, False

            # Gauge over_time / plain selector
            if gauge_name in info.metrics:
                matched_s = next((s for s in svcs if f'service="{s}"' in expr), None)
                src_map = gauge_avg if "avg_over_time" in info.functions else gauge_max
                if matched_s:
                    res = [{"metric": {"service": matched_s}, "value": [_BASE_EPOCH_S, f"{src_map[matched_s]:.2f}"]}]
                else:
                    res = [{"metric": {"service": s}, "value": [_BASE_EPOCH_S, f"{src_map[s]:.2f}"]} for s in svcs]
                return {"status": "success", "data": {"resultType": "vector", "result": res}}, False

            # Single counter rate selector
            if "dispatch_errors_total" in info.metrics:
                return {"status": "success", "data": {"resultType": "vector", "result": [{"metric": {"service": s}, "value": [_BASE_EPOCH_S, f"{err_rates[s]:.4f}"]} for s in svcs]}}, False
            if "rpc_calls_total" in info.metrics:
                return {"status": "success", "data": {"resultType": "vector", "result": [{"metric": {"service": s}, "value": [_BASE_EPOCH_S, f"{total_rates[s]:.2f}"]} for s in svcs]}}, False

            return {"isError": True, "error": f"Unknown metric in query '{expr}'. Available: {known_metrics}"}, True
        return {"isError": True, "error": f"Unknown tool '{name}'"}, True

    if mode == "histogram_p95":
        expected_val = exact_p95
        oracle_q = f'histogram_quantile(0.95, sum by (le) (rate({hist_bucket}{{service="{target_svc}"}}[5m])))'
        prompt = (
            f'Using Prometheus (`{_PROM_DS_UID}`), compute the p95 latency of `{target_svc}` from histogram '
            f'`{hist_bucket}` over `[5m]` using `histogram_quantile(0.95, sum by (le) (rate(...)))`. '
            f'Report the latency in seconds.'
        )
        oracle_ans = f"The p95 latency for `{target_svc}` on `{hist_base}` is {exact_p95:.4f} seconds ({exact_p95 * 1000:.1f} ms)."
    elif mode == "histogram_p99_top":
        expected_val = exact_p99
        oracle_q = f"histogram_quantile(0.99, sum by (le, service) (rate({hist_bucket}[5m])))"
        prompt = (
            f'Using Prometheus (`{_PROM_DS_UID}`), find the service with the highest p99 latency on '
            f'`{hist_bucket}` over `[5m]` using `histogram_quantile(0.99, sum by (le, service) (rate(...)))`. '
            f'Report the slowest service and its exact p99 latency in seconds.'
        )
        oracle_ans = f"The slowest service by p99 on `{hist_base}` is `{target_svc}` at {exact_p99:.4f} seconds ({exact_p99 * 1000:.1f} ms)."
    elif mode == "error_ratio":
        expected_val = exact_err_ratio
        oracle_q = f'sum(rate(dispatch_errors_total{{service="{target_svc}"}}[5m])) / sum(rate(rpc_calls_total{{service="{target_svc}"}}[5m]))'
        prompt = (
            f'Using Prometheus (`{_PROM_DS_UID}`), compute the error ratio for `{target_svc}` over `[5m]` '
            f'by dividing `rate(dispatch_errors_total)` by `rate(rpc_calls_total)`. Report the exact ratio or percentage.'
        )
        oracle_ans = f"The `[5m]` error ratio for `{target_svc}` is {exact_err_ratio:.4f} ({exact_err_pct:.2f}%)."
    elif mode == "gauge_agg":
        expected_val = exact_gauge
        oracle_q = f'{agg_fn}({gauge_name}{{service="{target_svc}"}}[1h])'
        prompt = (
            f'Using Prometheus (`{_PROM_DS_UID}`), compute the `{agg_fn}` of gauge metric `{gauge_name}` '
            f'for `{target_svc}` over `[1h]` (do NOT use `rate()` on a gauge!). Report the exact value.'
        )
        oracle_ans = f"The 1h `{agg_fn}` of `{gauge_name}` for `{target_svc}` is {exact_gauge:.2f}."
    else:
        expected_val = err_rates[target_svc]
        oracle_q = "topk(1, sum by (service) (rate(dispatch_errors_total[5m])))"
        prompt = (
            f'Using Prometheus (`{_PROM_DS_UID}`), find the single service with the highest error rate '
            f'on `dispatch_errors_total` over `[5m]` using `topk(1, sum by (service) (rate(...)))`. '
            f'Report the winning service and its exact error rate (req/s).'
        )
        oracle_ans = f"The highest error rate service is `{target_svc}` at {err_rates[target_svc]:.4f} req/s."

    def _grade(messages: list[dict[str, Any]], sess: MockSession) -> GradeResult:
        fails: list[str] = []
        valid_query = False
        for h in sess.history:
            if h.name != "query_prometheus" or h.is_error:
                continue
            expr = str(h.arguments.get("expr") or h.arguments.get("query") or "")
            info = extract_promql_info(expr)
            if not info.valid:
                continue
            ops = info.functions | info.aggregators
            if mode == "histogram_p95":
                if "histogram_quantile" in info.functions and "rate" in info.functions and "le" in info.grouping_labels and hist_bucket in info.metrics:
                    valid_query = True
            elif mode == "histogram_p99_top":
                if "histogram_quantile" in info.functions and "rate" in info.functions and "le" in info.grouping_labels and "service" in info.grouping_labels and hist_bucket in info.metrics:
                    valid_query = True
            elif mode == "error_ratio":
                if "rate" in info.functions and "dispatch_errors_total" in info.metrics and "rpc_calls_total" in info.metrics and "/" in expr:
                    valid_query = True
            elif mode == "gauge_agg":
                if gauge_name in info.metrics and agg_fn in info.functions and not any(f in info.functions for f in ("rate", "irate", "increase")):
                    valid_query = True
            elif mode == "topk_burn":
                if "topk" in ops and "rate" in info.functions and "dispatch_errors_total" in info.metrics:
                    valid_query = True

        if not valid_query:
            fails.append(f"invalid_or_missing_promql_{mode}")

        ans = _extract_final_assistant_text(messages)
        if not ans:
            return GradeResult(False, 0.0, fails + ["empty_final_response"])

        if mode in ("histogram_p95", "histogram_p99_top"):
            if not (_has_number(ans, expected_val, rel_tol=0.015) or _has_ms_value(ans, expected_val * 1000.0, rel_tol=0.02)):
                fails.append(f"wrong_latency_expected_{expected_val}")
        elif mode == "error_ratio":
            if not (_has_number(ans, exact_err_ratio, rel_tol=0.015) or _has_number(ans, exact_err_pct, rel_tol=0.015)):
                fails.append(f"wrong_ratio_expected_{exact_err_ratio:.4f}")
        else:
            if not _has_number(ans, expected_val, rel_tol=0.015):
                fails.append(f"wrong_value_expected_{expected_val}")

        if mode in ("histogram_p99_top", "topk_burn") and target_svc not in ans.lower():
            fails.append(f"missing_top_service_{target_svc}")

        total = 3 if mode in ("histogram_p99_top", "topk_burn") else 2
        score = max(0.0, (total - len(fails)) / total)
        return GradeResult(passed=(len(fails) == 0), score=round(score, 4), failed_checks=fails)

    def _oracle() -> list[dict[str, Any]]:
        s = _make_session()
        msgs: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        tcs = [_make_tool_call("c1", "query_prometheus", {"datasourceUid": _PROM_DS_UID, "expr": oracle_q})]
        msgs.append({"role": "assistant", "content": "", "tool_calls": tcs})
        res = s.call_tool("query_prometheus", {"datasourceUid": _PROM_DS_UID, "expr": oracle_q})
        msgs.append({"role": "tool", "tool_call_id": "c1", "name": "query_prometheus", "content": res})
        msgs.append({"role": "assistant", "content": oracle_ans})
        return msgs

    _make_session = lambda: MockSession(_handler)
    return ProceduralTask(
        task_id=f"proc-promql-{idx + 1:03d}",
        category="promql_query",
        prompt=prompt,
        openai_tools=copy.deepcopy(PROMQL_TOOLS),
        _session_factory=_make_session,
        _grader=_grade,
        _oracle_builder=_oracle,
        metadata={
            "mode": mode,
            "service": target_svc,
            "metric": gauge_name if mode == "gauge_agg" else hist_bucket,
            "agg_fn": agg_fn if mode == "gauge_agg" else None,
            "expected": expected_val,
            "exact_burn_rate": round(exact_burn_rate, 3),
        },
    )


# --- Public Generator ---

DEFAULT_COUNTS_BY_CATEGORY: dict[str, int] = {
    "dashboard_extend": 120,
    "logql_aggregate": 80,
    "tempo_trace_ms": 60,
    "multi_signal_rca": 80,
    "promql_query": 60,
}


def generate_procedural_tasks(
    seed: int = 2026,
    n_per_category: int | None = None,
    *,
    counts_by_category: dict[str, int] | None = None,
    blocklist_path: Path | None = None,
    check_contamination: bool = True,
) -> list[ProceduralTask]:
    """Generate seed-reproducible procedural observability tasks across 5 categories.

    Defaults to 400 tasks (dashboard_extend=120, logql_aggregate=80,
    multi_signal_rca=80, promql_query=60, tempo_trace_ms=60). Passing
    `n_per_category` preserves uniform-count behavior for backward compatibility.
    """
    if counts_by_category is not None:
        counts = {cat: int(counts_by_category.get(cat, 0)) for cat in ALL_PROCEDURAL_CATEGORIES}
    elif n_per_category is not None:
        counts = {cat: int(n_per_category) for cat in ALL_PROCEDURAL_CATEGORIES}
    else:
        counts = dict(DEFAULT_COUNTS_BY_CATEGORY)

    rng = random.Random(seed)
    local_terms, o11y_phrases = _get_blocklist(blocklist_path)
    tasks: list[ProceduralTask] = []

    for i in range(counts["dashboard_extend"]):
        tasks.append(_build_dashboard_extend_task(i, rng))
    for i in range(counts["logql_aggregate"]):
        tasks.append(_build_logql_aggregate_task(i, rng))
    for i in range(counts["tempo_trace_ms"]):
        tasks.append(_build_tempo_trace_ms_task(i, rng))
    for i in range(counts["multi_signal_rca"]):
        tasks.append(_build_multi_signal_rca_task(i, rng))
    for i in range(counts["promql_query"]):
        tasks.append(_build_promql_query_task(i, rng))

    if check_contamination:
        for t in tasks:
            assert_task_uncontaminated(t, local_terms, o11y_phrases)

    return tasks
