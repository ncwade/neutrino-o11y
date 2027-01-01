"""FastAPI OpenAI-compatible Observability RAG & Normalization Proxy."""

from __future__ import annotations

import argparse
import asyncio
import base64
import copy
import json
import math
import os
import re
import time
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from neutrino_o11y.gateway.guardrails import (
    DASHBOARD_WRITE_TOOLS,
    check_dashboard_write,
    check_duplicate_tool_calls,
    check_grounding,
    check_loki_truncation,
    ensure_tool_call_ids,
    format_dashboard_feedback,
    format_deferred_sibling_feedback,
    format_grounding_feedback,
    format_loki_truncation_feedback,
    format_loop_breaker_feedback,
)
from neutrino_o11y.gateway.normalizer import normalize_chat_completion
from neutrino_o11y.gateway.rag import HybridRAGRetriever, inject_rag_context
from neutrino_o11y.gateway.trajectory import TrajectoryLogger, TrajectoryRecord


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_opt_float(name: str) -> float | None:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    return float(raw.strip())


@dataclass
class ProxyConfig:
    """Configuration for the Neutrino-2 Observability Gateway proxy."""

    upstream_base_url: str = "http://127.0.0.1:8000/v1"
    upstream_api_key: str = ""
    rag_enabled: bool = True
    rag_max_chars: int = 2400
    rag_top_k: int = 4
    rag_recovery_max_chars: int = 700
    rag_recovery_top_k: int = 2
    compact_prom_ranges: bool = True
    prom_max_points: int = 20
    prom_max_sample: int = 12
    compact_tempo_metrics: bool = True
    compact_loki: bool = False
    loki_max_lines: int = 24
    loki_max_chars: int = 6000
    compact_tempo: bool = False
    tempo_max_spans: int = 20
    compact_dashboard: bool = False
    dashboard_max_chars: int = 8000
    max_tool_chars: int = 48000
    strip_think: bool = True
    extract_inline_tool_calls: bool = True
    guardrails_enabled: bool = False
    guardrail_dashboard_write: bool = True
    guardrail_loki_truncation: bool = False
    guardrail_grounding: bool = True
    guardrail_grounding_numbers: bool = False
    guardrail_loop_breaker: bool = True
    guardrail_max_retries: int = 3
    trajectory_log_path: str | None = None
    model_override: str | None = None
    temperature_override: float | None = None
    timeout_seconds: float = 600.0
    max_concurrent_upstream: int = 1
    host: str = "0.0.0.0"
    port: int = 8080

    @classmethod
    def from_env(cls) -> "ProxyConfig":
        return cls(
            upstream_base_url=os.getenv("NEUTRINO_UPSTREAM_URL", "http://127.0.0.1:8000/v1"),
            upstream_api_key=os.getenv("NEUTRINO_UPSTREAM_API_KEY", ""),
            rag_enabled=_env_bool("NEUTRINO_RAG_ENABLED", True),
            rag_max_chars=int(os.getenv("NEUTRINO_RAG_MAX_CHARS", "2400")),
            rag_top_k=int(os.getenv("NEUTRINO_RAG_TOP_K", "4")),
            rag_recovery_max_chars=int(os.getenv("NEUTRINO_RAG_RECOVERY_MAX_CHARS", "700")),
            rag_recovery_top_k=int(os.getenv("NEUTRINO_RAG_RECOVERY_TOP_K", "2")),
            compact_prom_ranges=_env_bool("NEUTRINO_COMPACT_PROM", True),
            prom_max_points=int(os.getenv("NEUTRINO_PROM_MAX_POINTS", "20")),
            prom_max_sample=int(os.getenv("NEUTRINO_PROM_MAX_SAMPLE", "12")),
            compact_tempo_metrics=_env_bool("NEUTRINO_COMPACT_TEMPO_METRICS", True),
            compact_loki=_env_bool("NEUTRINO_COMPACT_LOKI", False),
            loki_max_lines=int(os.getenv("NEUTRINO_LOKI_MAX_LINES", "24")),
            loki_max_chars=int(os.getenv("NEUTRINO_LOKI_MAX_CHARS", "6000")),
            compact_tempo=_env_bool("NEUTRINO_COMPACT_TEMPO", False),
            tempo_max_spans=int(os.getenv("NEUTRINO_TEMPO_MAX_SPANS", "20")),
            compact_dashboard=_env_bool("NEUTRINO_COMPACT_DASHBOARD", False),
            dashboard_max_chars=int(os.getenv("NEUTRINO_DASHBOARD_MAX_CHARS", "8000")),
            max_tool_chars=int(os.getenv("NEUTRINO_MAX_TOOL_CHARS", "48000")),
            strip_think=_env_bool("NEUTRINO_STRIP_THINK", True),
            extract_inline_tool_calls=_env_bool("NEUTRINO_EXTRACT_TOOL_CALLS", True),
            guardrails_enabled=_env_bool("NEUTRINO_GUARDRAILS_ENABLED", False),
            guardrail_dashboard_write=_env_bool("NEUTRINO_GUARDRAIL_DASHBOARD_WRITE", True),
            guardrail_loki_truncation=_env_bool("NEUTRINO_GUARDRAIL_LOKI_TRUNCATION", False),
            guardrail_grounding=_env_bool("NEUTRINO_GUARDRAIL_GROUNDING", True),
            guardrail_grounding_numbers=_env_bool("NEUTRINO_GUARDRAIL_GROUNDING_NUMBERS", False),
            guardrail_loop_breaker=_env_bool("NEUTRINO_GUARDRAIL_LOOP_BREAKER", True),
            guardrail_max_retries=max(0, int(os.getenv("NEUTRINO_GUARDRAIL_MAX_RETRIES", "3"))),
            trajectory_log_path=os.getenv("NEUTRINO_TRAJECTORY_LOG") or None,
            model_override=os.getenv("NEUTRINO_MODEL_OVERRIDE") or None,
            temperature_override=_env_opt_float("NEUTRINO_TEMPERATURE_OVERRIDE"),
            timeout_seconds=float(os.getenv("NEUTRINO_TIMEOUT", "600.0")),
            max_concurrent_upstream=max(1, int(os.getenv("NEUTRINO_MAX_CONCURRENT_UPSTREAM", "1"))),
            host=os.getenv("NEUTRINO_PROXY_HOST", "0.0.0.0"),
            port=int(os.getenv("NEUTRINO_PROXY_PORT", "8080")),
        )

    @property
    def normalized_upstream(self) -> str:
        return self.upstream_base_url.rstrip("/")


def _parse_prom_float(raw: Any) -> float | None:
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _summarize_prom_series(
    ser: dict[str, Any],
    *,
    max_points: int,
    max_sample: int,
) -> dict[str, Any] | None:
    vals = ser.get("values")
    if not isinstance(vals, list) or len(vals) <= max_points:
        return None

    # Validate tuple shape [timestamp, value].
    if not vals or not all(isinstance(pt, list) and len(pt) == 2 for pt in vals):
        return None

    finite_points: list[tuple[int, float]] = []
    nz_indices: list[int] = []
    for idx, (_ts, raw_v) in enumerate(vals):
        fv = _parse_prom_float(raw_v)
        if fv is None:
            continue
        finite_points.append((idx, fv))
        if fv != 0.0:
            nz_indices.append(idx)

    if finite_points:
        min_idx, min_val = min(finite_points, key=lambda p: p[1])
        max_idx, max_val = max(finite_points, key=lambda p: p[1])
        min_ts = vals[min_idx][0]
        max_ts = vals[max_idx][0]
        avg_val: float | None = round(sum(v for _, v in finite_points) / len(finite_points), 6)
    else:
        min_idx = 0
        max_idx = 0
        min_val = None
        max_val = None
        min_ts = None
        max_ts = None
        avg_val = None

    last_val = _parse_prom_float(vals[-1][1])

    # Always preserve first (0), peak (max_idx), and last (n-1); fill remaining
    # budget up to max_sample with evenly strided non-zero indices.
    must_keep = [0, max_idx, len(vals) - 1]
    chosen: set[int] = set()
    for idx in must_keep:
        if len(chosen) < max(1, max_sample):
            chosen.add(idx)

    remaining_slots = max_sample - len(chosen)
    if remaining_slots > 0 and nz_indices:
        candidates = [i for i in nz_indices if i not in chosen]
        if len(candidates) <= remaining_slots:
            chosen.update(candidates)
        else:
            step = (len(candidates) - 1) / max(1, remaining_slots - 1) if remaining_slots > 1 else 0
            for k in range(remaining_slots):
                pos = int(round(k * step))
                chosen.add(candidates[min(pos, len(candidates) - 1)])

    sample = [vals[i] for i in sorted(chosen)]
    return {
        "metric": ser.get("metric"),
        "n": len(vals),
        "start": vals[0][0],
        "end": vals[-1][0],
        "last": last_val,
        "min": min_val,
        "min_ts": min_ts,
        "max": max_val,
        "max_ts": max_ts,
        "avg": avg_val,
        "nonzero_n": len(nz_indices),
        "sample": sample,
    }


def compact_prometheus_tool_content(
    content: str,
    *,
    max_points: int = 20,
    max_sample: int = 12,
) -> str:
    """Deterministically summarize large Prometheus range-query arrays (KV-cache-safe).

    Supports ``{"data": [...]}``, ``{"data": {"result": [...]}}``, and bare list ``[...]``.
    Idempotent: compacted entries omit ``values``, so repeated passes return byte-identical output.
    """
    if not isinstance(content, str) or '"values"' not in content:
        return content

    try:
        obj = json.loads(content)
    except ValueError:
        return content

    def _compact_list(series_list: list[Any]) -> tuple[list[Any], bool]:
        out: list[Any] = []
        changed = False
        for item in series_list:
            if isinstance(item, dict):
                summary = _summarize_prom_series(item, max_points=max_points, max_sample=max_sample)
                if summary is not None:
                    out.append(summary)
                    changed = True
                    continue
            out.append(item)
        return out, changed

    if isinstance(obj, list):
        compacted, changed = _compact_list(obj)
        return json.dumps(compacted, separators=(",", ":")) if changed else content

    if isinstance(obj, dict):
        data = obj.get("data")
        if isinstance(data, list):
            compacted, changed = _compact_list(data)
            if not changed:
                return content
            updated = dict(obj)
            updated["data"] = compacted
            return json.dumps(updated, separators=(",", ":"))
        if isinstance(data, dict) and isinstance(data.get("result"), list):
            compacted, changed = _compact_list(data["result"])
            if not changed:
                return content
            updated_data = dict(data)
            updated_data["result"] = compacted
            updated = dict(obj)
            updated["data"] = updated_data
            return json.dumps(updated, separators=(",", ":"))

    return content


_COMPACTED_SENTINEL_COMPACT = '"_compacted":true'
_COMPACTED_SENTINEL_SPACED = '"_compacted": true'
_HEX_TRACE_ID_RE = re.compile(r"^[0-9a-fA-F]{16,32}$")
_LOG_ERROR_RE = re.compile(r"\b(?:error|err|fatal|panic|exception|timeout|timed out|refused|oom|warn|warning|5\d\d)\b", re.IGNORECASE)
_RAW_LOG_HINT_RE = re.compile(r"(?:\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}|\blevel=|\bmsg=|\berr=|\bstatus=|\btrace_id=|\{\s*\"(?:ts|timestamp|level|msg|line)\")", re.IGNORECASE)
_COMPACTION_NOTE_TEMPLATE = (
    "Raw log sample (returned_lines={n}; likely hit query limit). "
    "For exact counts, sums, or peak numeric values over the full window, run a LogQL metric query "
    "such as sum(count_over_time(...[window])) or max_over_time(... | logfmt | unwrap <field> [window])."
)
_DASHBOARD_EDIT_NOTE = (
    "Preserve ALL existing panels, templating, time, and uid when updating. "
    "Append new panels at y >= _next_grid_y with unique ids >= _next_panel_id "
    "(or use patch_dashboard), then verify with get_dashboard_by_uid."
)
_KEEP_SPAN_ATTRS = (
    "http.method",
    "http.route",
    "http.target",
    "http.status_code",
    "http.response.status_code",
    "db.system",
    "db.operation",
    "db.statement",
    "rpc.service",
    "rpc.method",
    "error.type",
    "exception.type",
    "exception.message",
)
_NOISE_PANEL_OPTIONS = ("tooltip", "legend", "text", "reduceOptions")


def _is_already_compacted(content: str) -> bool:
    return _COMPACTED_SENTINEL_COMPACT in content or _COMPACTED_SENTINEL_SPACED in content


def _cap_line(text: Any, max_len: int = 240) -> str:
    s = str(text).replace("\r", "")
    return s if len(s) <= max_len else s[: max_len - 3] + "..."


def _compact_loki_entries(
    entries: list[tuple[str, str, dict[str, Any]]],
    *,
    metadata: dict[str, Any] | None,
    max_lines: int,
    max_chars: int,
) -> str:
    total_lines = len(entries)
    if isinstance(metadata, dict) and isinstance(metadata.get("linesReturned"), int):
        total_lines = max(total_lines, metadata["linesReturned"])

    label_counts: dict[str, Counter[str]] = {}
    err_seen: list[str] = []
    err_keys: set[str] = set()
    for _ts, line, labels in entries:
        for k, v in labels.items():
            if k in ("__name__",):
                continue
            label_counts.setdefault(str(k), Counter())[str(v)] += 1
        if _LOG_ERROR_RE.search(line) and len(err_seen) < 8:
            norm = re.sub(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?", "<ts>", line)
            norm = re.sub(r"\b[0-9a-f]{16,32}\b", "<id>", norm, flags=re.IGNORECASE)
            key = norm[:140]
            if key not in err_keys:
                err_keys.add(key)
                err_seen.append(_cap_line(line))

    stream_labels = {
        k: dict(cnt.most_common(6))
        for k, cnt in sorted(label_counts.items())[:8]
    }
    head = [{"ts": ts, "line": _cap_line(line)} if ts else _cap_line(line) for ts, line, _ in entries[:8]]
    tail = (
        [{"ts": ts, "line": _cap_line(line)} if ts else _cap_line(line) for ts, line, _ in entries[-8:]]
        if len(entries) > 8
        else []
    )
    meta_truncated = bool(metadata.get("resultsTruncated")) if isinstance(metadata, dict) else False
    out: dict[str, Any] = {
        "_compacted": True,
        "returned_lines": total_lines,
        "results_truncated": meta_truncated or total_lines >= 50,
        "stream_labels": stream_labels,
        "head": head,
        "tail": tail,
    }
    if err_seen:
        out["error_patterns"] = err_seen
    if isinstance(metadata, dict):
        compact_meta = {
            k: metadata[k]
            for k in ("linesReturned", "maxLinesAllowed", "resultsTruncated", "totalLinesScanned", "startTime", "endTime")
            if k in metadata
        }
        if compact_meta:
            out["metadata"] = compact_meta
    if total_lines >= 50 or (total_lines >= max_lines and len(entries) > max_lines):
        out["_compaction_note"] = _COMPACTION_NOTE_TEMPLATE.format(n=total_lines)

    encoded = json.dumps(out, separators=(",", ":"), ensure_ascii=False)
    if len(encoded) > max_chars and out.get("tail"):
        out["tail"] = out["tail"][-4:]
        out["head"] = out["head"][:4]
        encoded = json.dumps(out, separators=(",", ":"), ensure_ascii=False)
    return encoded


def compact_loki_tool_content(
    content: str,
    *,
    max_lines: int = 24,
    max_chars: int = 6000,
) -> str:
    """Deterministically compact oversized/truncated Loki log outputs (KV-cache-safe, idempotent).

    Handles:
      - mcp-grafana ``{"data": [{"timestamp", "line", "labels"}, ...], "metadata": ...}``
      - mcp-grafana ``{"streams": [{"labels": ..., "lines": [{"timestamp", "line"}]}, ...], "metadata": ...}``
      - Loki HTTP API ``{"data": {"result": [{"stream": ..., "values": [[ts, line], ...]}]}}``
      - Bare list of log entry dicts ``[{"line": ..., "timestamp": ..., "labels": ...}, ...]``
      - Raw multi-line log output when clearly log-formatted and exceeding limits
    """
    if not isinstance(content, str) or not content or _is_already_compacted(content):
        return content

    stripped = content.lstrip()
    if stripped.startswith(("{", "[")):
        try:
            obj = json.loads(content)
        except ValueError:
            obj = None
        if obj is not None:
            entries: list[tuple[str, str, dict[str, Any]]] = []
            metadata: dict[str, Any] | None = None
            is_loki = False

            def _ingest_entry_list(items: list[Any]) -> bool:
                found = False
                for item in items:
                    if not isinstance(item, dict) or "line" not in item:
                        continue
                    ts = str(item.get("timestamp", item.get("ts", "")))
                    line = str(item.get("line", ""))
                    labels = item.get("labels") if isinstance(item.get("labels"), dict) else {}
                    entries.append((ts, line, labels))
                    found = True
                return found

            def _ingest_streams(streams: list[Any]) -> bool:
                found = False
                for st in streams:
                    if not isinstance(st, dict):
                        continue
                    labels = st.get("labels") or st.get("stream") or {}
                    if not isinstance(labels, dict):
                        labels = {}
                    # mcp-grafana format: lines = [{"timestamp", "line"}]
                    if isinstance(st.get("lines"), list):
                        for item in st["lines"]:
                            if isinstance(item, dict) and "line" in item:
                                entries.append((str(item.get("timestamp", "")), str(item.get("line", "")), labels))
                                found = True
                    # Loki HTTP format: values = [[ts, line_str], ...] (skip numeric Prometheus tuples!)
                    elif isinstance(st.get("values"), list) and isinstance(st.get("stream"), dict):
                        for pair in st["values"]:
                            if isinstance(pair, list) and len(pair) == 2 and isinstance(pair[1], str):
                                # Distinguish log line strings from numeric Prometheus values.
                                try:
                                    float(pair[1])
                                    is_num = True
                                except ValueError:
                                    is_num = False
                                if not is_num or "level" in labels or "service_name" in labels:
                                    entries.append((str(pair[0]), pair[1], labels))
                                    found = True
                return found

            if isinstance(obj, dict):
                if isinstance(obj.get("metadata"), dict):
                    metadata = obj["metadata"]
                if isinstance(obj.get("data"), list) and _ingest_entry_list(obj["data"]):
                    is_loki = True
                if isinstance(obj.get("streams"), list) and _ingest_streams(obj["streams"]):
                    is_loki = True
                if isinstance(obj.get("result"), list) and _ingest_streams(obj["result"]):
                    is_loki = True
                if isinstance(obj.get("data"), dict) and isinstance(obj["data"].get("result"), list):
                    if _ingest_streams(obj["data"]["result"]):
                        is_loki = True
            elif isinstance(obj, list) and obj and isinstance(obj[0], dict) and "line" in obj[0]:
                is_loki = _ingest_entry_list(obj)

            if not is_loki or not entries:
                return content

            total_lines = len(entries)
            if isinstance(metadata, dict) and isinstance(metadata.get("linesReturned"), int):
                total_lines = max(total_lines, metadata["linesReturned"])
            if total_lines <= max_lines and len(content) <= max_chars:
                return content
            return _compact_loki_entries(entries, metadata=metadata, max_lines=max_lines, max_chars=max_chars)

    # Raw multi-line log text fallback.
    lines = [ln for ln in content.splitlines() if ln.strip()]
    if len(lines) <= max_lines and len(content) <= max_chars:
        return content
    hint_hits = sum(1 for ln in lines[:20] if _RAW_LOG_HINT_RE.search(ln))
    if hint_hits < min(3, len(lines)):
        return content
    raw_entries = [("", ln, {}) for ln in lines]
    return _compact_loki_entries(raw_entries, metadata=None, max_lines=max_lines, max_chars=max_chars)


def _normalize_trace_id(raw: Any) -> tuple[str, str | None]:
    """Return (full_verbatim_trace_id, optional_raw_if_decoded_from_base64)."""
    if not raw:
        return "", None
    s = str(raw).strip()
    if _HEX_TRACE_ID_RE.fullmatch(s):
        return s, None
    try:
        decoded = base64.b64decode(s, validate=True)
        if len(decoded) == 16:
            return decoded.hex(), s
    except Exception:
        pass
    return s, None


def _extract_span_attrs(raw_attrs: Any) -> dict[str, Any]:
    full: dict[str, Any] = {}
    if isinstance(raw_attrs, dict):
        full = raw_attrs
    elif isinstance(raw_attrs, list):
        for item in raw_attrs:
            if not isinstance(item, dict) or "key" not in item:
                continue
            val = item.get("value")
            if isinstance(val, dict):
                for vt in ("stringValue", "intValue", "doubleValue", "boolValue"):
                    if vt in val:
                        full[str(item["key"])] = val[vt]
                        break
            else:
                full[str(item["key"])] = val
    compact: dict[str, Any] = {}
    for k in _KEEP_SPAN_ATTRS:
        if k in full and full[k] not in (None, ""):
            v = full[k]
            if k in ("db.statement", "exception.message") and isinstance(v, str):
                v = _cap_line(v, 160)
            compact[k] = v
    return compact


def _compute_span_duration_ms(span: dict[str, Any]) -> float | None:
    s_ns = span.get("startTimeUnixNano")
    e_ns = span.get("endTimeUnixNano")
    if s_ns is not None and e_ns is not None:
        try:
            si, ei = int(s_ns), int(e_ns)
            if ei >= si:
                return round((ei - si) / 1e6, 3)
        except (TypeError, ValueError):
            pass
    if "durationMs" in span and span["durationMs"] is not None:
        try:
            return round(float(span["durationMs"]), 3)
        except (TypeError, ValueError):
            pass
    if "durationNanos" in span and span["durationNanos"] is not None:
        try:
            return round(float(span["durationNanos"]) / 1e6, 3)
        except (TypeError, ValueError):
            pass
    return None


def _normalize_span_record(span: dict[str, Any], default_service: str = "") -> dict[str, Any]:
    attrs = _extract_span_attrs(span.get("attributes"))
    raw_full_attrs = span.get("attributes")
    svc = default_service
    if not svc and isinstance(raw_full_attrs, dict):
        svc = str(raw_full_attrs.get("service.name", ""))
    elif not svc and isinstance(raw_full_attrs, list):
        for item in raw_full_attrs:
            if isinstance(item, dict) and item.get("key") == "service.name" and isinstance(item.get("value"), dict):
                svc = str(item["value"].get("stringValue", ""))
                break

    status_obj = span.get("status") if isinstance(span.get("status"), dict) else {}
    raw_code = status_obj.get("code", "")
    status_msg = str(status_obj.get("message", "")).strip()
    code_str = str(raw_code).upper()
    http_raw = attrs.get("http.status_code", attrs.get("http.response.status_code"))
    http_status: int | None = None
    if http_raw is not None:
        try:
            http_status = int(http_raw)
        except (TypeError, ValueError):
            http_status = None

    is_err = (
        code_str in ("ERROR", "STATUS_CODE_ERROR", "2")
        or (http_status is not None and http_status >= 500)
    )
    dur_ms = _compute_span_duration_ms(span)
    start_ns: int | None = None
    if span.get("startTimeUnixNano") is not None:
        try:
            start_ns = int(span["startTimeUnixNano"])
        except (TypeError, ValueError):
            start_ns = None

    rec: dict[str, Any] = {
        "service": svc,
        "name": str(span.get("name", "")),
        "duration_ms": dur_ms,
        "status": "ERROR" if is_err else (code_str or "UNSET"),
        "_is_root": not bool(span.get("parentSpanId") or span.get("parentSpanID")),
        "_is_error": is_err,
        "_start_ns": start_ns,
    }
    if status_msg:
        rec["status_message"] = _cap_line(status_msg, 180)
    if http_status is not None:
        rec["http_status"] = http_status
    if attrs:
        rec["attrs"] = attrs
    return rec


def _strip_internal_span_keys(rec: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in rec.items() if not k.startswith("_")}


def _summarize_trace_spans(
    trace_id_raw: Any,
    span_records: list[dict[str, Any]],
    *,
    max_spans: int,
    metrics: Any = None,
) -> str:
    trace_id, raw_tid = _normalize_trace_id(trace_id_raw)
    root_candidates = [s for s in span_records if s["_is_root"]]
    if root_candidates:
        root = max(root_candidates, key=lambda s: s["duration_ms"] if s["duration_ms"] is not None else -1.0)
    elif span_records:
        root = min(
            span_records,
            key=lambda s: (
                s["_start_ns"] if s["_start_ns"] is not None else float("inf"),
                -(s["duration_ms"] if s["duration_ms"] is not None else -1.0),
            ),
        )
    else:
        root = None

    error_spans = [_strip_internal_span_keys(s) for s in span_records if s["_is_error"]]
    slowest_spans = [
        _strip_internal_span_keys(s)
        for s in sorted(
            span_records,
            key=lambda s: s["duration_ms"] if s["duration_ms"] is not None else -1.0,
            reverse=True,
        )[:max_spans]
    ]
    summary: dict[str, Any] = {
        "kind": "trace",
        "traceID": trace_id,
        "unit": "ms",
        "total_spans": len(span_records),
        "root_span": _strip_internal_span_keys(root) if root is not None else None,
        "error_spans": error_spans,
        "slowest_spans": slowest_spans,
    }
    if raw_tid is not None:
        summary["traceID_raw"] = raw_tid

    out: dict[str, Any] = {"_compacted": True, "_trace_summary": summary}
    if metrics is not None:
        out["metrics"] = metrics
    return json.dumps(out, separators=(",", ":"), ensure_ascii=False)


def compact_tempo_tool_content(content: str, *, max_spans: int = 20) -> str:
    """Deterministically compact Tempo search/get_trace outputs with explicit ms units (idempotent).

    Handles:
      - ``search_traces`` / ``search_tempo_traces``: ``{"traces": [...], ...}``
      - mcp-grafana v2 ``get_tempo_trace``: ``{"trace": {"traceId": ..., "services": [...]}}``
      - OTLP JSON: ``{"batches": [...]}`` / ``{"resourceSpans": [...]}``
      - Flat spans list: ``{"spans": [...]}``
    """
    if not isinstance(content, str) or not content or _is_already_compacted(content):
        return content
    if not content.lstrip().startswith("{"):
        return content

    try:
        obj = json.loads(content)
    except ValueError:
        return content
    if not isinstance(obj, dict):
        return content

    # 1. search_traces / search_tempo_traces
    if isinstance(obj.get("traces"), list):
        traces_in = obj["traces"]
        if not traces_in:
            return content
        norm_traces: list[dict[str, Any]] = []
        err_count = 0
        for tr in traces_in:
            if not isinstance(tr, dict):
                continue
            tid, raw_tid = _normalize_trace_id(tr.get("traceID") or tr.get("traceId"))
            dur_ms = tr.get("durationMs")
            dur_val: float | None = None
            if dur_ms is not None:
                try:
                    dur_val = round(float(dur_ms), 3)
                except (TypeError, ValueError):
                    dur_val = None
            svc_stats = tr.get("serviceStats") if isinstance(tr.get("serviceStats"), dict) else {}
            has_err = any(
                isinstance(st, dict) and (st.get("errorCount") or 0) > 0
                for st in svc_stats.values()
            )
            if has_err:
                err_count += 1
            entry: dict[str, Any] = {
                "traceID": tid,
                "rootServiceName": tr.get("rootServiceName"),
                "rootTraceName": tr.get("rootTraceName"),
                "duration_ms": dur_val,
                "unit": "ms",
                "has_error": has_err,
            }
            if raw_tid is not None:
                entry["traceID_raw"] = raw_tid
            if tr.get("startTimeUnixNano") is not None:
                entry["startTimeUnixNano"] = tr["startTimeUnixNano"]
            if svc_stats:
                entry["serviceStats"] = svc_stats
            norm_traces.append(entry)

        # Always keep all error traces plus slowest traces up to max_spans.
        norm_traces.sort(
            key=lambda t: (1 if t["has_error"] else 0, t["duration_ms"] if t["duration_ms"] is not None else -1.0),
            reverse=True,
        )
        kept = [t for t in norm_traces if t["has_error"]]
        seen_tids = {t["traceID"] for t in kept}
        for t in sorted(norm_traces, key=lambda x: x["duration_ms"] if x["duration_ms"] is not None else -1.0, reverse=True):
            if len(kept) >= max_spans:
                break
            if t["traceID"] not in seen_tids:
                kept.append(t)
                seen_tids.add(t["traceID"])

        out: dict[str, Any] = {
            "_compacted": True,
            "_trace_summary": {
                "kind": "search_traces",
                "unit": "ms",
                "total_traces": len(norm_traces),
                "error_traces": err_count,
                "traces": kept,
            },
        }
        if "metrics" in obj:
            out["metrics"] = obj["metrics"]
        return json.dumps(out, separators=(",", ":"), ensure_ascii=False)

    # 2. mcp-grafana v2 get_tempo_trace: {"trace": {"traceId": ..., "services": [...]}}
    trace_obj = obj.get("trace")
    if isinstance(trace_obj, dict) and isinstance(trace_obj.get("services"), list):
        spans_out: list[dict[str, Any]] = []
        tid_raw = trace_obj.get("traceId") or trace_obj.get("traceID")
        for svc_block in trace_obj["services"]:
            if not isinstance(svc_block, dict):
                continue
            svc_name = str(svc_block.get("serviceName", ""))
            for scope in svc_block.get("scopes") or []:
                if not isinstance(scope, dict):
                    continue
                for sp in scope.get("spans") or []:
                    if isinstance(sp, dict):
                        spans_out.append(_normalize_span_record(sp, default_service=svc_name))
        return _summarize_trace_spans(tid_raw, spans_out, max_spans=max_spans, metrics=obj.get("metrics"))

    # 3. OTLP JSON: {"batches": [...]} or {"resourceSpans": [...]}
    batches = obj.get("batches") if isinstance(obj.get("batches"), list) else (
        obj.get("resourceSpans") if isinstance(obj.get("resourceSpans"), list) else None
    )
    if batches is not None:
        spans_out = []
        tid_raw = None
        for batch in batches:
            if not isinstance(batch, dict):
                continue
            res_attrs = (batch.get("resource") or {}).get("attributes") if isinstance(batch.get("resource"), dict) else None
            svc_name = ""
            if isinstance(res_attrs, list):
                for a in res_attrs:
                    if isinstance(a, dict) and a.get("key") == "service.name" and isinstance(a.get("value"), dict):
                        svc_name = str(a["value"].get("stringValue", ""))
                        break
            elif isinstance(res_attrs, dict):
                svc_name = str(res_attrs.get("service.name", ""))
            scope_list = batch.get("scopeSpans") or batch.get("instrumentationLibrarySpans") or []
            for scope in scope_list:
                if not isinstance(scope, dict):
                    continue
                for sp in scope.get("spans") or []:
                    if isinstance(sp, dict):
                        if tid_raw is None:
                            tid_raw = sp.get("traceId") or sp.get("traceID")
                        spans_out.append(_normalize_span_record(sp, default_service=svc_name))
        if not spans_out:
            return content
        return _summarize_trace_spans(tid_raw, spans_out, max_spans=max_spans, metrics=obj.get("metrics"))

    # 4. Flat spans dict: {"spans": [...]}
    if isinstance(obj.get("spans"), list) and obj["spans"] and isinstance(obj["spans"][0], dict):
        spans_in = [s for s in obj["spans"] if isinstance(s, dict)]
        tid_raw = obj.get("traceID") or obj.get("traceId") or spans_in[0].get("traceID") or spans_in[0].get("traceId")
        spans_out = [_normalize_span_record(sp) for sp in spans_in]
        return _summarize_trace_spans(tid_raw, spans_out, max_spans=max_spans, metrics=obj.get("metrics"))

    return content


def _strip_panel_noise(panel: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for k, v in panel.items():
        if k in ("overrides", "links", "transformations") and v == []:
            continue
        if k == "options" and isinstance(v, dict):
            opts = {ok: ov for ok, ov in v.items() if ok not in _NOISE_PANEL_OPTIONS}
            if opts:
                cleaned["options"] = opts
            continue
        if k == "fieldConfig" and isinstance(v, dict):
            fc: dict[str, Any] = {}
            if isinstance(v.get("defaults"), dict):
                defs: dict[str, Any] = {}
                for dk, dv in v["defaults"].items():
                    if dk == "mappings" and dv == []:
                        continue
                    if dk == "custom":
                        continue
                    defs[dk] = dv
                fc["defaults"] = defs
            if v.get("overrides"):
                fc["overrides"] = v["overrides"]
            cleaned["fieldConfig"] = fc
            continue
        if k == "panels" and isinstance(v, list):
            cleaned["panels"] = [_strip_panel_noise(p) if isinstance(p, dict) else p for p in v]
            continue
        cleaned[k] = v
    return cleaned


def _iter_dashboard_panels(panels: list[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for p in panels:
        if not isinstance(p, dict):
            continue
        out.append(p)
        if isinstance(p.get("panels"), list):
            out.extend(_iter_dashboard_panels(p["panels"]))
    return out


def compact_dashboard_tool_content(content: str, *, max_chars: int = 8000) -> str:
    """Deterministically strip UI noise from large Grafana dashboard JSON while preserving structure.

    Only compacts when ``len(content) > max_chars``. Strictly idempotent via ``_compacted`` sentinel.
    """
    if not isinstance(content, str) or len(content) <= max_chars or _is_already_compacted(content):
        return content
    if not content.lstrip().startswith("{"):
        return content

    try:
        obj = json.loads(content)
    except ValueError:
        return content
    if not isinstance(obj, dict):
        return content

    wrapped = isinstance(obj.get("dashboard"), dict) and isinstance(obj["dashboard"].get("panels"), list)
    bare = isinstance(obj.get("panels"), list) and "schemaVersion" in obj
    if not wrapped and not bare:
        return content

    dash = dict(obj["dashboard"]) if wrapped else dict(obj)
    raw_panels = dash.get("panels") or []
    all_panels = _iter_dashboard_panels(raw_panels)
    dash["panels"] = [_strip_panel_noise(p) if isinstance(p, dict) else p for p in raw_panels]
    for noise_top in ("links",):
        if dash.get(noise_top) == []:
            dash.pop(noise_top, None)

    next_y = 0
    max_id = 0
    for p in all_panels:
        gp = p.get("gridPos")
        if isinstance(gp, dict) and isinstance(gp.get("y"), int) and isinstance(gp.get("h"), int):
            next_y = max(next_y, gp["y"] + gp["h"])
        pid = p.get("id")
        if isinstance(pid, int):
            max_id = max(max_id, pid)

    if wrapped:
        out: dict[str, Any] = dict(obj)
        out["dashboard"] = dash
    else:
        out = dash

    out["_compacted"] = True
    out["_existing_panel_count"] = len(all_panels)
    out["_next_grid_y"] = next_y
    out["_next_panel_id"] = max_id + 1
    out["_dashboard_edit_note"] = _DASHBOARD_EDIT_NOTE
    return json.dumps(out, separators=(",", ":"), ensure_ascii=False)


def _summarize_timeseries_points(
    vals: list[Any],
    *,
    max_points: int,
    max_sample: int,
) -> dict[str, Any] | None:
    """Summarize [ts, val] tuples or Tempo {"timestampMs": ..., "value": ...} dicts."""
    if not isinstance(vals, list) or len(vals) <= max_points:
        return None

    parsed_pts: list[tuple[Any, Any, Any]] = []  # (ts, raw_v, original_pt)
    for pt in vals:
        if isinstance(pt, list) and len(pt) == 2:
            parsed_pts.append((pt[0], pt[1], pt))
        elif isinstance(pt, dict):
            ts = pt.get("timestampMs", pt.get("timestamp", pt.get("ts")))
            if ts is not None:
                # Proto3 JSON omits default zero values (e.g. {"timestampMs": "..."} => 0.0).
                parsed_pts.append((ts, pt.get("value", 0.0), pt))
            else:
                return None
        else:
            return None

    finite_points: list[tuple[int, float]] = []
    nz_indices: list[int] = []
    for idx, (_ts, raw_v, _orig) in enumerate(parsed_pts):
        fv = _parse_prom_float(raw_v)
        if fv is None:
            continue
        finite_points.append((idx, fv))
        if fv != 0.0:
            nz_indices.append(idx)

    if finite_points:
        min_idx, min_val = min(finite_points, key=lambda p: p[1])
        max_idx, max_val = max(finite_points, key=lambda p: p[1])
        min_ts = parsed_pts[min_idx][0]
        max_ts = parsed_pts[max_idx][0]
        avg_val: float | None = round(sum(v for _, v in finite_points) / len(finite_points), 6)
    else:
        min_idx = 0
        max_idx = 0
        min_val = None
        max_val = None
        min_ts = None
        max_ts = None
        avg_val = None

    last_val = _parse_prom_float(parsed_pts[-1][1])

    must_keep = [0, max_idx, len(parsed_pts) - 1]
    chosen: set[int] = set()
    for idx in must_keep:
        if len(chosen) < max(1, max_sample):
            chosen.add(idx)

    remaining_slots = max_sample - len(chosen)
    if remaining_slots > 0 and nz_indices:
        candidates = [i for i in nz_indices if i not in chosen]
        if len(candidates) <= remaining_slots:
            chosen.update(candidates)
        else:
            step = (len(candidates) - 1) / max(1, remaining_slots - 1) if remaining_slots > 1 else 0
            for k in range(remaining_slots):
                pos = int(round(k * step))
                chosen.add(candidates[min(pos, len(candidates) - 1)])

    sample = [parsed_pts[i][2] for i in sorted(chosen)]
    return {
        "n": len(parsed_pts),
        "start": parsed_pts[0][0],
        "end": parsed_pts[-1][0],
        "last": last_val,
        "min": min_val,
        "min_ts": min_ts,
        "max": max_val,
        "max_ts": max_ts,
        "avg": avg_val,
        "nonzero_n": len(nz_indices),
        "sample": sample,
    }


def compact_tempo_metrics_tool_content(
    content: str,
    *,
    max_points: int = 20,
    max_sample: int = 12,
) -> str:
    """Deterministically compact Tempo ``query_tempo_metrics`` ``series[].samples[]`` arrays.

    Preserves the EXACT native JSON envelope (``{"series": [...], "metrics": ..., ...}``)
    and all non-sample series fields (e.g. ``labels``). Strictly idempotent (KV-cache-safe).
    """
    if not isinstance(content, str) or '"series"' not in content:
        return content
    if not content.lstrip().startswith("{"):
        return content

    try:
        obj = json.loads(content)
    except ValueError:
        return content
    if not isinstance(obj, dict) or not isinstance(obj.get("series"), list):
        return content

    out_series: list[Any] = []
    changed = False
    for ser in obj["series"]:
        if not isinstance(ser, dict):
            out_series.append(ser)
            continue
        arr_key: str | None = None
        if isinstance(ser.get("samples"), list) and len(ser["samples"]) > max_points:
            arr_key = "samples"
        elif isinstance(ser.get("values"), list) and len(ser["values"]) > max_points:
            arr_key = "values"
        if arr_key is None:
            out_series.append(ser)
            continue
        summary = _summarize_timeseries_points(ser[arr_key], max_points=max_points, max_sample=max_sample)
        if summary is None:
            out_series.append(ser)
            continue
        updated_ser = {k: v for k, v in ser.items() if k != arr_key}
        updated_ser.update(summary)
        # Compact oversized Tempo exemplars list (keep first, peak-value, last, and strided up to 8).
        ex = updated_ser.get("exemplars")
        if isinstance(ex, list) and len(ex) > 8:
            ex_keep: set[int] = {0, len(ex) - 1}
            peak_ex_idx = max(
                range(len(ex)),
                key=lambda i: _parse_prom_float(ex[i].get("value", 0.0)) if isinstance(ex[i], dict) and _parse_prom_float(ex[i].get("value", 0.0)) is not None else float("-inf"),
            )
            ex_keep.add(peak_ex_idx)
            rem = 8 - len(ex_keep)
            if rem > 0:
                cands = [i for i in range(len(ex)) if i not in ex_keep]
                step = (len(cands) - 1) / max(1, rem - 1) if rem > 1 else 0
                for k in range(rem):
                    ex_keep.add(cands[min(int(round(k * step)), len(cands) - 1)])
            updated_ser["exemplars_n"] = len(ex)
            updated_ser["exemplars"] = [ex[i] for i in sorted(ex_keep)]
        out_series.append(updated_ser)
        changed = True

    if not changed:
        return content
    updated = dict(obj)
    updated["series"] = out_series
    return json.dumps(updated, separators=(",", ":"), ensure_ascii=False)


def cap_tool_content(content: str, *, max_tool_chars: int = 48000) -> str:
    """Hard per-tool-message safety cap (head + marker + tail). Strictly idempotent."""
    if not isinstance(content, str) or max_tool_chars <= 0 or len(content) <= max_tool_chars:
        return content

    if max_tool_chars >= 44200:
        head_len = 36000
        tail_len = 8000
    else:
        head_len = int(max_tool_chars * 0.75)
        tail_len = int(max_tool_chars * 0.16)
    dropped = len(content) - head_len - tail_len
    marker = f"\n\n[truncated {dropped} chars to stay within 64k context window]\n\n"
    if len(marker) + head_len + tail_len > max_tool_chars:
        head_len = max(0, max_tool_chars - tail_len - len(marker))
    tail_part = content[-tail_len:] if tail_len > 0 else ""
    return f"{content[:head_len]}{marker}{tail_part}"


def _compact_tool_messages(
    messages: list[dict[str, Any]],
    *,
    compact_prom: bool = True,
    max_points: int = 20,
    max_sample: int = 12,
    compact_tempo_metrics: bool = True,
    compact_loki: bool = False,
    loki_max_lines: int = 24,
    loki_max_chars: int = 6000,
    compact_tempo: bool = False,
    tempo_max_spans: int = 20,
    compact_dashboard: bool = False,
    dashboard_max_chars: int = 8000,
    max_tool_chars: int = 48000,
) -> list[dict[str, Any]]:
    """Idempotently compact tool outputs across ALL tool messages 0..N (KV-cache-safe)."""

    def _apply_all(text: str) -> str:
        if compact_prom:
            text = compact_prometheus_tool_content(text, max_points=max_points, max_sample=max_sample)
        if compact_tempo_metrics:
            text = compact_tempo_metrics_tool_content(text, max_points=max_points, max_sample=max_sample)
        if compact_loki:
            text = compact_loki_tool_content(text, max_lines=loki_max_lines, max_chars=loki_max_chars)
        if compact_tempo:
            text = compact_tempo_tool_content(text, max_spans=tempo_max_spans)
        if compact_dashboard:
            text = compact_dashboard_tool_content(text, max_chars=dashboard_max_chars)
        if max_tool_chars > 0:
            text = cap_tool_content(text, max_tool_chars=max_tool_chars)
        return text

    out = [copy.deepcopy(m) for m in messages]
    for msg in out:
        if msg.get("role") != "tool":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            msg["content"] = _apply_all(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                    part["text"] = _apply_all(part["text"])
    return out


def _build_upstream_headers(request: Request, config: ProxyConfig) -> dict[str, str]:
    headers: dict[str, str] = {"Content-Type": "application/json"}
    incoming_auth = request.headers.get("authorization")
    if incoming_auth:
        headers["Authorization"] = incoming_auth
    elif config.upstream_api_key:
        headers["Authorization"] = f"Bearer {config.upstream_api_key}"
    return headers


def create_app(
    config: ProxyConfig | None = None,
    *,
    retriever: HybridRAGRetriever | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Create the FastAPI OpenAI-compatible gateway application."""
    cfg = config or ProxyConfig.from_env()
    rag = retriever or HybridRAGRetriever()
    logger = TrajectoryLogger(cfg.trajectory_log_path) if cfg.trajectory_log_path else None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        client_kwargs: dict[str, Any] = {
            "timeout": httpx.Timeout(cfg.timeout_seconds),
        }
        if transport is not None:
            client_kwargs["transport"] = transport
        async with httpx.AsyncClient(**client_kwargs) as client:
            app.state.http_client = client
            yield

    app = FastAPI(
        title="Neutrino-2 Observability Gateway",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.config = cfg
    app.state.retriever = rag
    app.state.trajectory_logger = logger
    app.state.upstream_sem = asyncio.Semaphore(max(1, cfg.max_concurrent_upstream))

    def _client() -> httpx.AsyncClient:
        client = getattr(app.state, "http_client", None)
        if client is None:
            client = httpx.AsyncClient(timeout=httpx.Timeout(cfg.timeout_seconds), transport=transport)
            app.state.http_client = client
        return client

    @app.get("/health")
    async def health(deep: bool = False) -> dict[str, Any]:
        info: dict[str, Any] = {
            "status": "ok",
            "upstream": cfg.normalized_upstream,
            "rag_enabled": cfg.rag_enabled,
            "kb_chunks": len(rag.chunks),
            "strip_think": cfg.strip_think,
            "compact_tempo_metrics": cfg.compact_tempo_metrics,
            "max_tool_chars": cfg.max_tool_chars,
            "temperature_override": cfg.temperature_override,
            "guardrails_enabled": cfg.guardrails_enabled,
            "guardrail_dashboard_write": cfg.guardrail_dashboard_write,
            "guardrail_loki_truncation": cfg.guardrail_loki_truncation,
            "guardrail_grounding": cfg.guardrail_grounding,
            "guardrail_grounding_numbers": cfg.guardrail_grounding_numbers,
            "guardrail_loop_breaker": cfg.guardrail_loop_breaker,
            "guardrail_max_retries": cfg.guardrail_max_retries,
            "trajectory_logging": logger is not None,
        }
        if deep:
            try:
                resp = await _client().get(f"{cfg.normalized_upstream}/models")
                info["upstream_status"] = resp.status_code
                info["upstream_reachable"] = resp.status_code < 500
            except httpx.HTTPError as exc:
                info["upstream_reachable"] = False
                info["upstream_error"] = str(exc)
        return info

    @app.get("/v1/models")
    async def list_models(request: Request) -> JSONResponse:
        headers = _build_upstream_headers(request, cfg)
        try:
            resp = await _client().get(f"{cfg.normalized_upstream}/models", headers=headers)
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Upstream unreachable: {exc}") from exc

        try:
            payload = resp.json()
        except ValueError:
            return JSONResponse(status_code=resp.status_code, content={"raw": resp.text})
        return JSONResponse(status_code=resp.status_code, content=payload)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Any:
        try:
            body: dict[str, Any] = await request.json()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc

        messages = body.get("messages")
        if not isinstance(messages, list):
            raise HTTPException(status_code=400, detail="Request body must include a 'messages' list.")

        orig_messages = messages
        rag_chunk_ids: list[str] = []
        error_recovery_triggered = False

        if (
            cfg.compact_prom_ranges
            or cfg.compact_tempo_metrics
            or cfg.compact_loki
            or cfg.compact_tempo
            or cfg.compact_dashboard
            or cfg.max_tool_chars > 0
        ):
            body["messages"] = _compact_tool_messages(
                messages,
                compact_prom=cfg.compact_prom_ranges,
                max_points=cfg.prom_max_points,
                max_sample=cfg.prom_max_sample,
                compact_tempo_metrics=cfg.compact_tempo_metrics,
                compact_loki=cfg.compact_loki,
                loki_max_lines=cfg.loki_max_lines,
                loki_max_chars=cfg.loki_max_chars,
                compact_tempo=cfg.compact_tempo,
                tempo_max_spans=cfg.tempo_max_spans,
                compact_dashboard=cfg.compact_dashboard,
                dashboard_max_chars=cfg.dashboard_max_chars,
                max_tool_chars=cfg.max_tool_chars,
            )

        if cfg.rag_enabled:
            injected, results, err_ctx = inject_rag_context(
                body["messages"],
                rag,
                top_k=cfg.rag_top_k,
                max_chars=cfg.rag_max_chars,
                recovery_top_k=cfg.rag_recovery_top_k,
                recovery_max_chars=cfg.rag_recovery_max_chars,
            )
            body["messages"] = injected
            rag_chunk_ids = [r.chunk.id for r in results]
            error_recovery_triggered = err_ctx.is_error

        if cfg.model_override:
            body["model"] = cfg.model_override
        if cfg.temperature_override is not None:
            body["temperature"] = cfg.temperature_override

        headers = _build_upstream_headers(request, cfg)
        upstream_url = f"{cfg.normalized_upstream}/chat/completions"
        resp_headers = {
            "X-Neutrino-RAG-Chunks": ",".join(rag_chunk_ids),
            "X-Neutrino-Error-Recovery": "true" if error_recovery_triggered else "false",
            "X-Neutrino-Guardrails-Triggered": "",
            "X-Neutrino-Guardrails-Retries": "0",
        }

        if body.get("stream"):
            async def _stream() -> AsyncIterator[bytes]:
                async with app.state.upstream_sem:
                    async with _client().stream("POST", upstream_url, json=body, headers=headers) as upstream_resp:
                        async for chunk in upstream_resp.aiter_bytes():
                            yield chunk

            return StreamingResponse(
                _stream(),
                media_type="text/event-stream",
                headers=resp_headers,
            )

        t0 = time.perf_counter()
        working_messages: list[dict[str, Any]] = list(body["messages"])
        max_retries = max(0, cfg.guardrail_max_retries) if cfg.guardrails_enabled else 0
        total_retries = 0
        per_guard_retries: dict[str, int] = {
            "dashboard_write": 0,
            "loop_breaker": 0,
            "loki_truncation": 0,
            "grounding": 0,
        }
        triggered_guardrails: list[str] = []

        def _record_guardrail(name: str) -> None:
            per_guard_retries[name] = per_guard_retries.get(name, 0) + 1
            if name not in triggered_guardrails:
                triggered_guardrails.append(name)

        normalized: dict[str, Any] = {}
        while True:
            req_body = dict(body)
            req_body["messages"] = working_messages
            try:
                async with app.state.upstream_sem:
                    upstream_resp = await _client().post(upstream_url, json=req_body, headers=headers)
            except httpx.HTTPError as exc:
                raise HTTPException(status_code=502, detail=f"Upstream unreachable: {exc}") from exc

            if upstream_resp.status_code >= 400:
                resp_headers["X-Neutrino-Guardrails-Triggered"] = ",".join(triggered_guardrails)
                resp_headers["X-Neutrino-Guardrails-Retries"] = str(total_retries)
                try:
                    err_payload = upstream_resp.json()
                except ValueError:
                    err_payload = {"error": {"message": upstream_resp.text, "type": "upstream_error"}}
                return JSONResponse(status_code=upstream_resp.status_code, content=err_payload, headers=resp_headers)

            try:
                raw_payload = upstream_resp.json()
            except ValueError as exc:
                raise HTTPException(status_code=502, detail=f"Upstream returned invalid JSON: {exc}") from exc

            normalized = normalize_chat_completion(
                raw_payload,
                strip_think=cfg.strip_think,
                extract_inline_tool_calls=cfg.extract_inline_tool_calls,
            )

            if not cfg.guardrails_enabled or total_retries >= max_retries:
                break

            choices = normalized.get("choices") or []
            assistant_msg = choices[0].get("message") if (choices and isinstance(choices[0], dict)) else None
            if not isinstance(assistant_msg, dict):
                break

            tool_calls = assistant_msg.get("tool_calls")
            if isinstance(tool_calls, list) and tool_calls:
                blocked_by_dashboard: dict[int, list[str]] = {}
                if cfg.guardrail_dashboard_write and per_guard_retries["dashboard_write"] < 2:
                    for idx, tc in enumerate(tool_calls):
                        if not isinstance(tc, dict):
                            continue
                        fn = tc.get("function") or {}
                        tname = str(fn.get("name") or "")
                        if tname in DASHBOARD_WRITE_TOOLS:
                            issues = check_dashboard_write(working_messages, tname, fn.get("arguments"))
                            if issues:
                                blocked_by_dashboard[idx] = issues

                blocked_by_loop: list[int] = []
                if cfg.guardrail_loop_breaker and per_guard_retries["loop_breaker"] < 2:
                    dup_indices = check_duplicate_tool_calls(working_messages, tool_calls, lookback_turns=2)
                    blocked_by_loop = [i for i in dup_indices if i not in blocked_by_dashboard]

                if blocked_by_dashboard or blocked_by_loop:
                    cloned_tcs = ensure_tool_call_ids(tool_calls, prefix=f"guard_{total_retries + 1}")
                    working_messages.append(
                        {
                            "role": "assistant",
                            "content": assistant_msg.get("content"),
                            "tool_calls": cloned_tcs,
                        }
                    )
                    for idx, tc in enumerate(cloned_tcs):
                        fn_name = str((tc.get("function") or {}).get("name") or "")
                        if idx in blocked_by_dashboard:
                            fb = format_dashboard_feedback(blocked_by_dashboard[idx])
                        elif idx in blocked_by_loop:
                            fb = format_loop_breaker_feedback(fn_name)
                        else:
                            fb = format_deferred_sibling_feedback()
                        working_messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": str(tc["id"]),
                                "name": fn_name,
                                "content": fb,
                            }
                        )
                    if blocked_by_dashboard:
                        _record_guardrail("dashboard_write")
                    if blocked_by_loop:
                        _record_guardrail("loop_breaker")
                    total_retries += 1
                    continue
                break

            assistant_text = assistant_msg.get("content")
            if isinstance(assistant_text, str) and assistant_text.strip():
                if cfg.guardrail_loki_truncation and per_guard_retries["loki_truncation"] < 1:
                    trunc_reason = check_loki_truncation(working_messages, assistant_text)
                    if trunc_reason:
                        working_messages.append({"role": "assistant", "content": assistant_text})
                        working_messages.append(
                            {"role": "user", "content": format_loki_truncation_feedback(trunc_reason)}
                        )
                        _record_guardrail("loki_truncation")
                        total_retries += 1
                        continue

                if cfg.guardrail_grounding and per_guard_retries["grounding"] < 1:
                    bad_tids, bad_nums = check_grounding(
                        working_messages,
                        assistant_text,
                        check_numbers=cfg.guardrail_grounding_numbers,
                    )
                    if bad_tids or bad_nums:
                        working_messages.append({"role": "assistant", "content": assistant_text})
                        working_messages.append(
                            {"role": "user", "content": format_grounding_feedback(bad_tids, bad_nums)}
                        )
                        _record_guardrail("grounding")
                        total_retries += 1
                        continue
            break

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        resp_headers["X-Neutrino-Guardrails-Triggered"] = ",".join(triggered_guardrails)
        resp_headers["X-Neutrino-Guardrails-Retries"] = str(total_retries)

        if logger is not None:
            assistant_msg = {}
            choices = normalized.get("choices") or []
            if choices and isinstance(choices[0], dict):
                assistant_msg = choices[0].get("message") or {}
            logged_messages = list(orig_messages) + ([assistant_msg] if assistant_msg else [])
            usage = normalized.get("usage") or {}
            logger.append(
                TrajectoryRecord(
                    id=str(normalized.get("id") or uuid.uuid4().hex),
                    source="gateway_proxy",
                    task_category=request.headers.get("x-neutrino-task-category", "proxy"),
                    tools=list(body.get("tools") or []),
                    messages=logged_messages,
                    passed=None,
                    metadata={
                        "model": normalized.get("model") or body.get("model"),
                        "latency_ms": latency_ms,
                        "rag_chunks": rag_chunk_ids,
                        "error_recovery_triggered": error_recovery_triggered,
                        "guardrails_enabled": cfg.guardrails_enabled,
                        "guardrails_triggered": triggered_guardrails,
                        "guardrails_retries": total_retries,
                        "total_tokens": usage.get("total_tokens"),
                    },
                )
            )

        return JSONResponse(status_code=200, content=normalized, headers=resp_headers)

    return app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Neutrino-2 Observability RAG Gateway Proxy")
    parser.add_argument("--host", default=os.getenv("NEUTRINO_PROXY_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.getenv("NEUTRINO_PROXY_PORT", "8080")))
    parser.add_argument("--upstream", default=os.getenv("NEUTRINO_UPSTREAM_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--upstream-api-key", default=os.getenv("NEUTRINO_UPSTREAM_API_KEY", ""))
    parser.add_argument("--rag", action=argparse.BooleanOptionalAction, default=_env_bool("NEUTRINO_RAG_ENABLED", True))
    parser.add_argument("--rag-max-chars", type=int, default=int(os.getenv("NEUTRINO_RAG_MAX_CHARS", "2400")))
    parser.add_argument("--rag-top-k", type=int, default=int(os.getenv("NEUTRINO_RAG_TOP_K", "4")))
    parser.add_argument("--compact-prom", action=argparse.BooleanOptionalAction, default=_env_bool("NEUTRINO_COMPACT_PROM", True))
    parser.add_argument("--prom-max-points", type=int, default=int(os.getenv("NEUTRINO_PROM_MAX_POINTS", "20")))
    parser.add_argument("--prom-max-sample", type=int, default=int(os.getenv("NEUTRINO_PROM_MAX_SAMPLE", "12")))
    parser.add_argument("--compact-tempo-metrics", action=argparse.BooleanOptionalAction, default=_env_bool("NEUTRINO_COMPACT_TEMPO_METRICS", True))
    parser.add_argument("--compact-loki", action=argparse.BooleanOptionalAction, default=_env_bool("NEUTRINO_COMPACT_LOKI", False))
    parser.add_argument("--loki-max-lines", type=int, default=int(os.getenv("NEUTRINO_LOKI_MAX_LINES", "24")))
    parser.add_argument("--loki-max-chars", type=int, default=int(os.getenv("NEUTRINO_LOKI_MAX_CHARS", "6000")))
    parser.add_argument("--compact-tempo", action=argparse.BooleanOptionalAction, default=_env_bool("NEUTRINO_COMPACT_TEMPO", False))
    parser.add_argument("--tempo-max-spans", type=int, default=int(os.getenv("NEUTRINO_TEMPO_MAX_SPANS", "20")))
    parser.add_argument("--compact-dashboard", action=argparse.BooleanOptionalAction, default=_env_bool("NEUTRINO_COMPACT_DASHBOARD", False))
    parser.add_argument("--dashboard-max-chars", type=int, default=int(os.getenv("NEUTRINO_DASHBOARD_MAX_CHARS", "8000")))
    parser.add_argument("--max-tool-chars", type=int, default=int(os.getenv("NEUTRINO_MAX_TOOL_CHARS", "48000")))
    parser.add_argument("--strip-think", action=argparse.BooleanOptionalAction, default=_env_bool("NEUTRINO_STRIP_THINK", True))
    parser.add_argument("--guardrails", action=argparse.BooleanOptionalAction, default=_env_bool("NEUTRINO_GUARDRAILS_ENABLED", False))
    parser.add_argument("--guardrail-dashboard-write", action=argparse.BooleanOptionalAction, default=_env_bool("NEUTRINO_GUARDRAIL_DASHBOARD_WRITE", True))
    parser.add_argument("--guardrail-loki-truncation", action=argparse.BooleanOptionalAction, default=_env_bool("NEUTRINO_GUARDRAIL_LOKI_TRUNCATION", False))
    parser.add_argument("--guardrail-grounding", action=argparse.BooleanOptionalAction, default=_env_bool("NEUTRINO_GUARDRAIL_GROUNDING", True))
    parser.add_argument("--guardrail-grounding-numbers", action=argparse.BooleanOptionalAction, default=_env_bool("NEUTRINO_GUARDRAIL_GROUNDING_NUMBERS", False))
    parser.add_argument("--guardrail-loop-breaker", action=argparse.BooleanOptionalAction, default=_env_bool("NEUTRINO_GUARDRAIL_LOOP_BREAKER", True))
    parser.add_argument("--guardrail-max-retries", type=int, default=int(os.getenv("NEUTRINO_GUARDRAIL_MAX_RETRIES", "3")))
    parser.add_argument("--log-trajectories", default=os.getenv("NEUTRINO_TRAJECTORY_LOG") or None)
    parser.add_argument("--model-override", default=os.getenv("NEUTRINO_MODEL_OVERRIDE") or None)
    parser.add_argument("--temperature-override", type=float, default=_env_opt_float("NEUTRINO_TEMPERATURE_OVERRIDE"))
    parser.add_argument("--timeout", type=float, default=float(os.getenv("NEUTRINO_TIMEOUT", "600.0")))
    parser.add_argument("--max-concurrent-upstream", type=int, default=int(os.getenv("NEUTRINO_MAX_CONCURRENT_UPSTREAM", "1")))
    args = parser.parse_args(argv)

    cfg = ProxyConfig(
        upstream_base_url=args.upstream,
        upstream_api_key=args.upstream_api_key,
        rag_enabled=args.rag,
        rag_max_chars=args.rag_max_chars,
        rag_top_k=args.rag_top_k,
        compact_prom_ranges=args.compact_prom,
        prom_max_points=args.prom_max_points,
        prom_max_sample=args.prom_max_sample,
        compact_tempo_metrics=args.compact_tempo_metrics,
        compact_loki=args.compact_loki,
        loki_max_lines=args.loki_max_lines,
        loki_max_chars=args.loki_max_chars,
        compact_tempo=args.compact_tempo,
        tempo_max_spans=args.tempo_max_spans,
        compact_dashboard=args.compact_dashboard,
        dashboard_max_chars=args.dashboard_max_chars,
        max_tool_chars=args.max_tool_chars,
        strip_think=args.strip_think,
        guardrails_enabled=args.guardrails,
        guardrail_dashboard_write=args.guardrail_dashboard_write,
        guardrail_loki_truncation=args.guardrail_loki_truncation,
        guardrail_grounding=args.guardrail_grounding,
        guardrail_grounding_numbers=args.guardrail_grounding_numbers,
        guardrail_loop_breaker=args.guardrail_loop_breaker,
        guardrail_max_retries=max(0, args.guardrail_max_retries),
        trajectory_log_path=args.log_trajectories,
        model_override=args.model_override,
        temperature_override=args.temperature_override,
        timeout_seconds=args.timeout,
        max_concurrent_upstream=max(1, args.max_concurrent_upstream),
        host=args.host,
        port=args.port,
    )
    app = create_app(cfg)
    uvicorn.run(app, host=cfg.host, port=cfg.port)


if __name__ == "__main__":
    main()
