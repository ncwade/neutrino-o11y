"""Deterministic, zero-contamination gateway guardrails and self-check loops."""

from __future__ import annotations

import base64
import copy
import json
import math
import re
from typing import Any, Sequence

from neutrino_o11y.gateway.rag import RAG_MARKER, RECOVERY_HINT_MARKER

DASHBOARD_WRITE_TOOLS = frozenset({"update_dashboard", "patch_dashboard"})
DASHBOARD_READ_TOOLS = frozenset({"get_dashboard_by_uid", "get_dashboard"})

_STRING_LITERAL_RE = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')
_PROM_RANGE_RE = re.compile(r"\[\s*(?:\d+[smhdwy]|\$[a-zA-Z_][a-zA-Z0-9_]*)\s*\]")
_PROM_RANGE_FUNC_RE = re.compile(
    r"\b(?:max_over_time|min_over_time|avg_over_time|sum_over_time|count_over_time|"
    r"last_over_time|quantile_over_time|stddev_over_time|stdvar_over_time|"
    r"rate|irate|increase|delta|idelta|deriv|changes|resets|histogram_quantile)\s*\("
)
_PROM_AGG_MOD_RE = re.compile(r"\s*(?:by|without)\s*\([^)]*\)\s*", re.IGNORECASE)
_LOGQL_COUNT_FUNC_RE = re.compile(
    r"\b(?:count_over_time|bytes_over_time|rate|bytes_rate|absent_over_time)\s*\([^)]*\[\s*(?:\d+[smhdwy]|\$[a-zA-Z_][a-zA-Z0-9_]*)\s*\]"
)
_LOGQL_UNWRAP_FUNC_RE = re.compile(
    r"\b(?:max_over_time|min_over_time|avg_over_time|sum_over_time|stdvar_over_time|"
    r"stddev_over_time|quantile_over_time|first_over_time|last_over_time)\s*\([^)]*\bunwrap\b[^)]*\[\s*(?:\d+[smhdwy]|\$[a-zA-Z_][a-zA-Z0-9_]*)\s*\]"
)
_USER_QUANT_INTENT_RE = re.compile(
    r"\b(?:how many|count|counts|total|sum|peak|max|maximum|min|minimum|slowest|fastest|"
    r"highest|largest|most|number of|rate|frequency|average|avg|mean|median|p50|p90|p95|p99|"
    r"latency|duration)\b",
    re.IGNORECASE,
)
_LOGQL_HINT_RE = re.compile(r"(?:\|=|\|~|!=|!~|\|\s*(?:json|logfmt|regexp|pattern|line_format|unwrap)\b)")

_STAT_PANEL_TYPES = frozenset({"stat", "gauge", "bargauge"})
_GRID_MAX_COLS = 24

_TRACE_ID_HEX_RE = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{32}(?![0-9a-fA-F])")
_BASE64_16B_RE = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{22}==(?![A-Za-z0-9+/=])")

_URL_RE = re.compile(r"https?://\S+")
_INLINE_CODE_QUERY_RE = re.compile(r"`[^`]*[(){}\[\]|=][^`]*`")
_ISO_TS_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?\b"
)
_CLOCK_TIME_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?Z?\b")
_SEMVER_RE = re.compile(r"\bv\d+(?:\.\d+)+(?:-[a-zA-Z0-9._-]+)?\b", re.IGNORECASE)
_QUANTILE_LABEL_RE = re.compile(r"\bp(?:50|75|90|95|99(?:\.9+)?)\b", re.IGNORECASE)
_WINDOW_PHRASE_RE = re.compile(
    r"\b(?:last|past|over(?:\s+the)?|previous|prior|within|preceding|window(?:\s+of)?|"
    r"offset(?:\s+by)?|lookback(?:\s+of)?)\s+(?:the\s+)?(?:last\s+|past\s+)?~?\s*\d+(?:\.\d+)?\s*"
    r"(?:s|sec|secs|seconds?|m|min|mins|minutes?|h|hr|hrs|hours?|d|days?|w|weeks?)\b",
    re.IGNORECASE,
)
_SHORT_WINDOW_TOKEN_RE = re.compile(r"(?<![a-zA-Z0-9_])\d+[mhdw](?![a-zA-Z0-9_])", re.IGNORECASE)
_BRACKET_RANGE_RE = re.compile(r"\[\s*\d+[smhdwy]\s*\]", re.IGNORECASE)
_LIST_PREFIX_RE = re.compile(r"(?m)^\s*\d+[.)]\s+")
_STRUCTURAL_LABEL_RE = re.compile(
    r"\b(?:port|panel|row|id|uid|line|col|column|step|version|schemaVersion|http/|status(?:\s+code)?|"
    r"code|top|limit|offset|replica|tier|level|phase|priority|retry|attempt)\s*[:=#]?\s*\d+(?:\.\d+)?\b",
    re.IGNORECASE,
)
_PORT_COLON_RE = re.compile(r"(?<=[a-zA-Z0-9.\]]):[1-9]\d{1,4}\b")
_HEX_ID_LONG_RE = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{16,}(?![0-9a-fA-F])")
_HYPHEN_ID_WITH_DIGITS_RE = re.compile(r"\b[a-zA-Z][a-zA-Z0-9]*-[a-zA-Z0-9-]*\d[a-zA-Z0-9-]*\b")
_RANGE_WITH_UNIT_RE = re.compile(
    r"(?<![a-zA-Z0-9_])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(?:[-–—]|to)\s*"
    r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(ms|us|µs|ns|sec|secs|seconds?|s|%)(?![a-zA-Z0-9_])",
    re.IGNORECASE,
)
_NUMBER_TOKEN_RE = re.compile(
    r"(?<![a-zA-Z0-9_])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    r"(?:\s*(ms|us|µs|ns|sec|secs|seconds?|s|%))?(?![a-zA-Z0-9_])",
    re.IGNORECASE,
)
_LOKI_QUANT_CONTEXT_RE = re.compile(
    r"\b(?:total|count|counts|sum|peak|max|maximum|min|minimum|highest|lowest|slowest|fastest|"
    r"average|avg|mean|median|exactly|approx(?:imately)?|about|around|logged|returned|recorded|"
    r"occurred|triggered|saw|seen|emitted|matched|matches|lines?|entries|events?|logs?|warnings?|"
    r"errors?|requests?|occurrences?|deploys?|deployments?|rollouts?|spikes?|keys?|lag|latency|"
    r"duration)\b",
    re.IGNORECASE,
)
_LOKI_METRIC_UNIT_RE = re.compile(
    r"\b\d[\d,]*(?:\.\d+)?\s*(?:ms|us|µs|ns|sec|secs|seconds?|s|%|bytes?|kb|mb|gb|"
    r"lines?|entries|events?|logs?|warnings?|errors?|requests?|occurrences?|matches?|deploys?|deployments?|rollouts?|keys?)\b",
    re.IGNORECASE,
)

_HTTP_STATUS_CODES = frozenset(
    {
        100, 101, 102, 200, 201, 202, 203, 204, 206, 300, 301, 302, 303, 304, 307, 308,
        400, 401, 403, 404, 405, 406, 408, 409, 410, 412, 413, 415, 418, 422, 429,
        500, 501, 502, 503, 504, 505, 507, 508, 511,
    }
)
_JSONPATH_PART_RE = re.compile(r"([a-zA-Z_][a-zA-Z0-9_]*)(?:\[(\d+|-)\]|/(\d+|-))?")
_TIME_UNIT_NORMALIZE = {
    "ms": "ms",
    "us": "us",
    "µs": "us",
    "ns": "ns",
    "s": "s",
    "sec": "s",
    "secs": "s",
    "second": "s",
    "seconds": "s",
    "%": "%",
}


def _strip_marker_block(text: str, marker: str) -> str:
    idx = text.find(marker)
    return text[:idx].rstrip() if idx != -1 else text


def _message_text(msg: dict[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return " ".join(parts)
    return ""


def _parse_args_dict(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
        except ValueError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _scrub_strings(expr: str) -> str:
    return _STRING_LITERAL_RE.sub('""', expr)


def canonical_tool_signature(name: str, arguments: Any) -> str:
    """Return a canonical signature independent of JSON key order or whitespace."""
    norm_name = (name or "").strip()
    if isinstance(arguments, str):
        raw = arguments.strip()
        try:
            parsed = json.loads(raw) if raw else {}
            canon_args = json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        except ValueError:
            canon_args = raw
    else:
        try:
            canon_args = json.dumps(arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        except TypeError:
            canon_args = str(arguments)
    return f"{norm_name}:{canon_args}"


def ensure_tool_call_ids(tool_calls: Sequence[dict[str, Any]], *, prefix: str) -> list[dict[str, Any]]:
    """Return cloned tool calls guaranteed to carry unique ``id`` strings."""
    cloned: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx, tc in enumerate(tool_calls):
        item = copy.deepcopy(tc)
        cid = str(item.get("id") or "").strip()
        if not cid or cid in seen:
            cid = f"{prefix}_{idx}"
        item["id"] = cid
        seen.add(cid)
        cloned.append(item)
    return cloned


def extract_prior_tool_pairs(messages: Sequence[dict[str, Any]]) -> list[tuple[str, dict[str, Any], str]]:
    """Return ``(tool_name, parsed_args, tool_content)`` pairs across ``messages`` in order."""
    calls_by_id: dict[str, tuple[str, dict[str, Any]]] = {}
    pairs: list[tuple[str, dict[str, Any], str]] = []
    for msg in messages:
        role = msg.get("role")
        if role == "assistant" and isinstance(msg.get("tool_calls"), list):
            for tc in msg["tool_calls"]:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                cid = str(tc.get("id") or "")
                tname = str(fn.get("name") or "")
                targs = _parse_args_dict(fn.get("arguments"))
                if cid:
                    calls_by_id[cid] = (tname, targs)
        elif role == "tool":
            cid = str(msg.get("tool_call_id") or "")
            tname, targs = calls_by_id.get(cid, (str(msg.get("name") or ""), {}))
            if not tname:
                tname = str(msg.get("name") or "")
            content = _strip_marker_block(_message_text(msg), RECOVERY_HINT_MARKER)
            pairs.append((tname, targs, content))
    return pairs


def check_duplicate_tool_calls(
    messages: Sequence[dict[str, Any]],
    tool_calls: Sequence[dict[str, Any]],
    *,
    lookback_turns: int = 2,
) -> list[int]:
    """Return indices of tool calls repeating an identical call within recent turns."""
    recent_sigs: set[str] = set()
    assistant_turns_seen = 0
    for msg in reversed(messages):
        if msg.get("role") != "assistant":
            continue
        tcs = msg.get("tool_calls")
        if not isinstance(tcs, list) or not tcs:
            continue
        for tc in tcs:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            recent_sigs.add(canonical_tool_signature(str(fn.get("name") or ""), fn.get("arguments")))
        assistant_turns_seen += 1
        if assistant_turns_seen >= lookback_turns:
            break

    dup_indices: list[int] = []
    seen_this_turn: set[str] = set()
    for idx, tc in enumerate(tool_calls):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        sig = canonical_tool_signature(str(fn.get("name") or ""), fn.get("arguments"))
        if sig in recent_sigs or sig in seen_this_turn:
            dup_indices.append(idx)
        seen_this_turn.add(sig)
    return dup_indices


# ---------------------------------------------------------------------------
# Guardrail 1: Dashboard write validation
# ---------------------------------------------------------------------------


def _extract_dashboard_obj(payload: Any) -> dict[str, Any] | None:
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except ValueError:
            return None
    if not isinstance(payload, dict):
        return None
    if isinstance(payload.get("dashboard"), dict):
        return payload["dashboard"]
    if isinstance(payload.get("panels"), list):
        return payload
    return None


def _find_prior_dashboard(
    messages: Sequence[dict[str, Any]],
    target_uid: str | None,
) -> dict[str, Any] | None:
    reads: list[tuple[str, dict[str, Any]]] = []
    for tname, targs, content in extract_prior_tool_pairs(messages):
        if tname not in DASHBOARD_READ_TOOLS:
            continue
        dash = _extract_dashboard_obj(content)
        if dash is None:
            continue
        uid = str(dash.get("uid") or targs.get("uid") or "").strip()
        reads.append((uid, dash))

    if not reads:
        return None
    if target_uid:
        for uid, dash in reversed(reads):
            if uid == target_uid:
                return dash
    distinct_uids = {uid for uid, _ in reads if uid}
    if len(distinct_uids) <= 1:
        return reads[-1][1]
    return None


def _parse_ops_path(raw_path: str) -> list[str | int | None] | None:
    p = (raw_path or "").strip()
    if not p:
        return None
    if p.startswith("/"):
        tokens: list[str | int | None] = []
        for seg in p.lstrip("/").split("/"):
            seg = seg.strip()
            if seg == "-":
                tokens.append(None)
            elif seg.isdigit():
                tokens.append(int(seg))
            else:
                tokens.append(seg)
        return tokens
    if p.startswith("$."):
        tokens = []
        for part in p[2:].split("."):
            part = part.strip()
            m = _JSONPATH_PART_RE.fullmatch(part)
            if not m:
                return None
            tokens.append(m.group(1))
            idx_tok = m.group(2) if m.group(2) is not None else m.group(3)
            if idx_tok is not None:
                tokens.append(None if idx_tok == "-" else int(idx_tok))
        return tokens
    return None


def _apply_single_dashboard_op(dash: dict[str, Any], op_item: dict[str, Any]) -> None:
    op = str(op_item.get("op") or "").strip().lower()
    raw_path = str(op_item.get("path") or "")
    tokens = _parse_ops_path(raw_path)
    if not tokens:
        return
    # Walk to parent container.
    curr: Any = dash
    for tok in tokens[:-1]:
        if isinstance(tok, str):
            if isinstance(curr, dict):
                if tok not in curr:
                    if op in ("add", "replace"):
                        curr[tok] = [] if isinstance(tokens[-1], (int, type(None))) else {}
                    else:
                        return
                curr = curr[tok]
            else:
                return
        elif isinstance(tok, int):
            if isinstance(curr, list) and 0 <= tok < len(curr):
                curr = curr[tok]
            else:
                return
        else:
            return

    leaf = tokens[-1]
    val = copy.deepcopy(op_item.get("value"))
    if op == "add":
        if leaf is None and isinstance(curr, list):
            curr.append(val)
        elif isinstance(leaf, int) and isinstance(curr, list):
            if 0 <= leaf <= len(curr):
                curr.insert(leaf, val)
            else:
                curr.append(val)
        elif isinstance(leaf, str) and isinstance(curr, dict):
            curr[leaf] = val
    elif op == "replace":
        if isinstance(leaf, int) and isinstance(curr, list) and 0 <= leaf < len(curr):
            curr[leaf] = val
        elif isinstance(leaf, str) and isinstance(curr, dict):
            curr[leaf] = val
    elif op == "remove":
        if isinstance(leaf, int) and isinstance(curr, list) and 0 <= leaf < len(curr):
            curr.pop(leaf)
        elif isinstance(leaf, str) and isinstance(curr, dict):
            curr.pop(leaf, None)


def _normalize_panel_id(raw_id: Any) -> int | str | None:
    if isinstance(raw_id, bool) or raw_id is None:
        return None
    if isinstance(raw_id, int):
        return raw_id
    if isinstance(raw_id, str) and raw_id.strip():
        s = raw_id.strip()
        return int(s) if s.isdigit() else s
    return None


def _collect_panels_recursive(panels: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if not isinstance(panels, list):
        return found
    for item in panels:
        if not isinstance(item, dict):
            continue
        found.append(item)
        if isinstance(item.get("panels"), list):
            found.extend(_collect_panels_recursive(item["panels"]))
    return found


def _panel_label(panel: dict[str, Any]) -> str:
    pid = _normalize_panel_id(panel.get("id"))
    title = str(panel.get("title") or "").strip()
    if pid is not None and title:
        return f"panel id={pid} ('{title}')"
    if pid is not None:
        return f"panel id={pid}"
    if title:
        return f"panel '{title}'"
    return "unnamed panel"


def _panel_fingerprint(panel: dict[str, Any]) -> str:
    return json.dumps(panel, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _find_grid_overlaps_and_bounds(
    panels: Sequence[dict[str, Any]],
    *,
    touched_fps: set[str] | None = None,
    scope: str = "top-level",
) -> list[str]:
    issues: list[str] = []
    non_row_rects: list[tuple[dict[str, Any], float, float, float, float, bool]] = []

    for panel in panels:
        gp = panel.get("gridPos")
        is_touched = touched_fps is None or _panel_fingerprint(panel) in touched_fps
        is_row = str(panel.get("type") or "").strip().lower() == "row"
        if not isinstance(gp, dict):
            continue
        x, y, w, h = gp.get("x"), gp.get("y"), gp.get("w"), gp.get("h")
        nums = (x, y, w, h)
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in nums):
            if is_touched:
                issues.append(f"Invalid non-numeric gridPos on {_panel_label(panel)}: {gp}")
            continue
        xf, yf, wf, hf = float(x), float(y), float(w), float(h)
        if is_touched:
            bad_dims: list[str] = []
            if xf < 0:
                bad_dims.append(f"x={x} < 0")
            if yf < 0:
                bad_dims.append(f"y={y} < 0")
            if wf <= 0:
                bad_dims.append(f"w={w} <= 0")
            if hf <= 0:
                bad_dims.append(f"h={h} <= 0")
            if wf > 0 and xf + wf > _GRID_MAX_COLS:
                bad_dims.append(f"x+w={x + w} > {_GRID_MAX_COLS}")
            if bad_dims:
                issues.append(
                    f"Out-of-bounds gridPos on {_panel_label(panel)} ({scope}): {', '.join(bad_dims)}"
                )
        if not is_row and wf > 0 and hf > 0:
            non_row_rects.append((panel, xf, yf, wf, hf, is_touched))

    for i in range(len(non_row_rects)):
        pa, ax, ay, aw, ah, ta = non_row_rects[i]
        for j in range(i + 1, len(non_row_rects)):
            pb, bx, by, bw, bh, tb = non_row_rects[j]
            if not (ta or tb):
                continue
            if ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah:
                issues.append(
                    f"Overlapping gridPos ({scope}): {_panel_label(pa)} "
                    f"(x={pa['gridPos']['x']},y={pa['gridPos']['y']},w={pa['gridPos']['w']},h={pa['gridPos']['h']}) "
                    f"overlaps {_panel_label(pb)} "
                    f"(x={pb['gridPos']['x']},y={pb['gridPos']['y']},w={pb['gridPos']['w']},h={pb['gridPos']['h']})"
                )

    for panel in panels:
        if str(panel.get("type") or "").strip().lower() == "row" and isinstance(panel.get("panels"), list):
            nested = [p for p in panel["panels"] if isinstance(p, dict)]
            issues.extend(
                _find_grid_overlaps_and_bounds(
                    nested,
                    touched_fps=touched_fps,
                    scope=f"row {_panel_label(panel)}",
                )
            )
    return issues


def _find_bare_instant_aggs(expr: str) -> list[str]:
    """Find bare instant ``max(...)`` / ``min(...)`` / ``avg(...)`` calls lacking a range selector."""
    scrubbed = _scrub_strings(expr)
    hits: list[str] = []
    n = len(scrubbed)
    i = 0
    while i < n:
        ch = scrubbed[i]
        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (scrubbed[i].isalnum() or scrubbed[i] == "_"):
                i += 1
            ident = scrubbed[start:i]
            if ident not in ("max", "min", "avg"):
                continue
            pos = i
            mod_m = _PROM_AGG_MOD_RE.match(scrubbed[pos:])
            if mod_m:
                pos += mod_m.end()
            while pos < n and scrubbed[pos].isspace():
                pos += 1
            if pos >= n or scrubbed[pos] != "(":
                continue
            # Scan balanced parentheses for this aggregator call.
            depth = 1
            j = pos + 1
            while j < n and depth > 0:
                if scrubbed[j] == "(":
                    depth += 1
                elif scrubbed[j] == ")":
                    depth -= 1
                j += 1
            if depth != 0:
                continue
            inner = scrubbed[pos + 1 : j - 1]
            has_range = bool(_PROM_RANGE_RE.search(inner) or _PROM_RANGE_FUNC_RE.search(inner))
            if not has_range:
                snippet = expr[start:j].strip()
                hits.append(snippet if len(snippet) <= 80 else snippet[:77] + "...")
            # Continue scanning after the call header so nested args can be checked if needed.
            continue
        i += 1
    return hits


def _is_loki_target(panel: dict[str, Any], target: dict[str, Any], expr: str) -> bool:
    for ds_holder in (target.get("datasource"), panel.get("datasource")):
        if isinstance(ds_holder, dict):
            ds_type = str(ds_holder.get("type") or "").strip().lower()
            ds_uid = str(ds_holder.get("uid") or "").strip().lower()
            if "loki" in ds_type or ds_uid == "loki":
                return True
        elif isinstance(ds_holder, str) and "loki" in ds_holder.lower():
            return True
    scrubbed = _scrub_strings(expr).lstrip()
    if scrubbed.startswith("{") and _LOGQL_HINT_RE.search(scrubbed):
        return True
    if _is_metric_logql(scrubbed):
        return True
    return False


def _check_panel_promql(
    panels: Sequence[dict[str, Any]],
    *,
    touched_fps: set[str] | None = None,
) -> list[str]:
    issues: list[str] = []
    for panel in panels:
        if touched_fps is not None and _panel_fingerprint(panel) not in touched_fps:
            continue
        ptype = str(panel.get("type") or "").strip().lower()
        targets = panel.get("targets")
        if not isinstance(targets, list):
            continue
        for target in targets:
            if not isinstance(target, dict):
                continue
            expr = target.get("expr")
            if not isinstance(expr, str) or not expr.strip():
                continue
            if _is_loki_target(panel, target, expr):
                continue
            scrubbed = _scrub_strings(expr)
            is_ratio = "/" in scrubbed
            if ptype not in _STAT_PANEL_TYPES and not is_ratio:
                continue
            bad = _find_bare_instant_aggs(expr)
            if bad:
                joined = ", ".join(f"`{b}`" for b in bad[:2])
                issues.append(
                    f"Bare instant aggregator without range vector in {_panel_label(panel)} "
                    f"(type='{ptype or 'unknown'}'): {joined}; use *_over_time(...[$__range]) "
                    f"or aggregate over rate(...[$__range])."
                )
    return issues


def check_dashboard_write(
    messages: Sequence[dict[str, Any]],
    tool_name: str,
    arguments: Any,
) -> list[str]:
    """Validate ``update_dashboard`` / ``patch_dashboard`` calls against prior reads and layout rules."""
    if tool_name not in DASHBOARD_WRITE_TOOLS:
        return []

    args = _parse_args_dict(arguments)
    if not args:
        return []

    proposed_dash = _extract_dashboard_obj(args.get("dashboard"))
    target_uid = str(args.get("uid") or (proposed_dash.get("uid") if proposed_dash else "") or "").strip() or None
    prior_dash = _find_prior_dashboard(messages, target_uid)
    ops = args.get("operations") if isinstance(args.get("operations"), list) else (
        args.get("patch") if isinstance(args.get("patch"), list) else None
    )

    if proposed_dash is None and ops is not None:
        if prior_dash is not None:
            simulated = copy.deepcopy(prior_dash)
            for op_item in ops:
                if isinstance(op_item, dict):
                    _apply_single_dashboard_op(simulated, op_item)
            proposed_dash = simulated
        else:
            # No prior read available: still validate panels introduced directly in op values.
            op_panels = [
                op_item["value"]
                for op_item in ops
                if isinstance(op_item, dict)
                and str(op_item.get("op") or "").lower() in ("add", "replace")
                and isinstance(op_item.get("value"), dict)
                and ("gridPos" in op_item["value"] or "targets" in op_item["value"])
            ]
            if not op_panels:
                return []
            issues = _find_grid_overlaps_and_bounds(op_panels, touched_fps=None, scope="operations")
            issues.extend(_check_panel_promql(op_panels, touched_fps=None))
            return issues

    if proposed_dash is None:
        return []

    top_panels = [p for p in (proposed_dash.get("panels") or []) if isinstance(p, dict)]
    all_proposed = _collect_panels_recursive(top_panels)
    issues: list[str] = []
    touched_fps: set[str] | None = None

    if prior_dash is not None:
        prior_top = [p for p in (prior_dash.get("panels") or []) if isinstance(p, dict)]
        all_prior = _collect_panels_recursive(prior_top)
        prior_ids = {pid for p in all_prior if (pid := _normalize_panel_id(p.get("id"))) is not None}
        proposed_ids = {pid for p in all_proposed if (pid := _normalize_panel_id(p.get("id"))) is not None}
        dropped_ids = sorted(prior_ids - proposed_ids, key=lambda v: (isinstance(v, str), str(v)))
        if dropped_ids:
            issues.append(
                f"Write drops previously existing panel ID(s): {dropped_ids}. "
                f"Preserve all existing panels (including nested row panels)."
            )

        # Check row/nested panel collapse or unexpected loss.
        for p in prior_top:
            if str(p.get("type") or "").strip().lower() != "row":
                continue
            nested_prior_ids = {
                pid
                for np in _collect_panels_recursive(p.get("panels") or [])
                if (pid := _normalize_panel_id(np.get("id"))) is not None
            }
            if nested_prior_ids:
                missing_nested = sorted(nested_prior_ids - proposed_ids, key=lambda v: (isinstance(v, str), str(v)))
                if missing_nested:
                    issues.append(
                        f"Row {_panel_label(p)} collapsed or lost nested panel ID(s): {missing_nested}."
                    )

        prior_fps = {_panel_fingerprint(p) for p in all_prior}
        touched_fps = {_panel_fingerprint(p) for p in all_proposed if _panel_fingerprint(p) not in prior_fps}

    issues.extend(_find_grid_overlaps_and_bounds(top_panels, touched_fps=touched_fps, scope="top-level"))
    issues.extend(_check_panel_promql(all_proposed, touched_fps=touched_fps))
    return issues


# ---------------------------------------------------------------------------
# Guardrail 2: Loki raw-log truncation bounce-back
# ---------------------------------------------------------------------------


def _extract_logql_arg(targs: dict[str, Any]) -> str:
    for key in ("logql", "query", "expr"):
        val = targs.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _is_metric_logql(logql: str) -> bool:
    """Return True only for syntactically valid LogQL metric queries with a range vector."""
    if not logql:
        return False
    scrubbed = _scrub_strings(logql)
    if _LOGQL_COUNT_FUNC_RE.search(scrubbed):
        return True
    if _LOGQL_UNWRAP_FUNC_RE.search(scrubbed):
        return True
    return False


def _count_loki_returned_lines(obj: dict[str, Any]) -> int:
    total = 0
    if isinstance(obj.get("data"), list):
        total += sum(1 for x in obj["data"] if isinstance(x, dict) and "line" in x)
    if isinstance(obj.get("streams"), list):
        for st in obj["streams"]:
            if isinstance(st, dict) and isinstance(st.get("lines"), list):
                total += len(st["lines"])
    data_obj = obj.get("data")
    if isinstance(data_obj, dict) and isinstance(data_obj.get("result"), list):
        for st in data_obj["result"]:
            if isinstance(st, dict) and isinstance(st.get("values"), list):
                total += len(st["values"])
    return total


def _loki_output_looks_truncated(content: str, targs: dict[str, Any]) -> str | None:
    stripped = content.lstrip()
    if not stripped or stripped.lower() in ("[]", "{}", "null"):
        return None
    if "[truncated " in content and "chars to stay within" in content:
        return "tool output was truncated to fit context window"

    limit_arg = targs.get("limit")
    limit = limit_arg if isinstance(limit_arg, int) and not isinstance(limit_arg, bool) and limit_arg > 0 else None

    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
        except ValueError:
            obj = None
        if isinstance(obj, dict):
            if obj.get("isError") is True or isinstance(obj.get("error"), str):
                return None
            if obj.get("_compacted") is True:
                if obj.get("results_truncated") is True or "_compaction_note" in obj:
                    n = obj.get("returned_lines", "unknown")
                    return f"compacted raw log sample (returned_lines={n}) marked truncated"
                return None
            meta = obj.get("metadata") if isinstance(obj.get("metadata"), dict) else {}
            explicit_truncated = meta.get("resultsTruncated")
            if explicit_truncated is True:
                n = meta.get("linesReturned")
                return f"metadata.resultsTruncated=true (linesReturned={n})"
            if explicit_truncated is False:
                return None
            lines_ret = meta.get("linesReturned")
            max_allowed = meta.get("maxLinesAllowed")
            if isinstance(lines_ret, int) and lines_ret > 0:
                if isinstance(max_allowed, int) and max_allowed > 0 and lines_ret >= max_allowed:
                    return f"linesReturned={lines_ret} reached maxLinesAllowed={max_allowed}"
                if limit is not None and lines_ret >= limit:
                    return f"linesReturned={lines_ret} reached limit={limit}"
                if lines_ret >= 50:
                    return f"linesReturned={lines_ret} >= 50"
            counted = _count_loki_returned_lines(obj)
            if counted > 0:
                if limit is not None and counted >= limit:
                    return f"returned {counted} lines reaching limit={limit}"
                if counted >= 50:
                    return f"returned {counted} raw log lines (>= 50)"
    return None


def _answer_makes_quantitative_claim(text: str) -> bool:
    cleaned = _mask_non_metric_text(text)
    if _LOKI_METRIC_UNIT_RE.search(cleaned):
        return True
    for m in _NUMBER_TOKEN_RE.finditer(cleaned):
        raw = m.group(1).replace(",", "")
        unit = m.group(2)
        try:
            val = float(raw)
        except ValueError:
            continue
        if val == 0.0:
            continue
        is_int_text = "." not in raw and "e" not in raw.lower()
        if is_int_text and not unit:
            iv = int(round(val))
            if iv in _HTTP_STATUS_CODES or 1970 <= iv <= 2099:
                continue
        start = max(0, m.start() - 40)
        end = min(len(cleaned), m.end() + 40)
        if _LOKI_QUANT_CONTEXT_RE.search(cleaned[start:end]):
            return True
    return False


def check_loki_truncation(
    messages: Sequence[dict[str, Any]],
    assistant_text: str,
) -> str | None:
    """Return a truncation reason when raw Loki logs truncated and draft cites numeric totals/peaks."""
    if not assistant_text or not assistant_text.strip():
        return None

    first_user = ""
    for msg in messages:
        if msg.get("role") == "user":
            first_user = _strip_marker_block(_message_text(msg), RAG_MARKER)
            break
    if first_user and not _USER_QUANT_INTENT_RE.search(first_user):
        return None

    trunc_reason: str | None = None
    saw_metric_logql = False
    for tname, targs, content in extract_prior_tool_pairs(messages):
        if tname in DASHBOARD_WRITE_TOOLS or tname in DASHBOARD_READ_TOOLS:
            return None
        if "loki" not in tname.lower():
            continue
        logql = _extract_logql_arg(targs)
        if _is_metric_logql(logql):
            saw_metric_logql = True
            continue
        if tname in ("query_loki_logs",) or logql:
            if trunc_reason is None:
                trunc_reason = _loki_output_looks_truncated(content, targs)

    if saw_metric_logql or trunc_reason is None:
        return None
    if not _answer_makes_quantitative_claim(assistant_text):
        return None
    return trunc_reason


# ---------------------------------------------------------------------------
# Guardrail 3: Grounding check (trace IDs & numeric metrics)
# ---------------------------------------------------------------------------


def _extract_trace_ids(text: str) -> set[str]:
    found = {m.group(0).lower() for m in _TRACE_ID_HEX_RE.finditer(text)}
    for m in _BASE64_16B_RE.finditer(text):
        try:
            decoded = base64.b64decode(m.group(0), validate=True)
            if len(decoded) == 16:
                found.add(decoded.hex().lower())
        except Exception:
            continue
    return found


def _collect_numbers_from_obj(obj: Any, out: set[float]) -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        fv = float(obj)
        if math.isfinite(fv):
            out.add(fv)
        return
    if isinstance(obj, str):
        stripped = obj.strip()
        if not stripped:
            return
        if stripped.startswith(("{", "[")):
            try:
                parsed = json.loads(stripped)
            except ValueError:
                parsed = None
            if parsed is not None:
                _collect_numbers_from_obj(parsed, out)
                return
        for m in _NUMBER_TOKEN_RE.finditer(_HEX_ID_LONG_RE.sub(" ", stripped)):
            try:
                fv = float(m.group(1).replace(",", ""))
            except ValueError:
                continue
            if math.isfinite(fv):
                out.add(fv)
        return
    if isinstance(obj, list):
        for item in obj:
            _collect_numbers_from_obj(item, out)
        return
    if isinstance(obj, dict):
        # Derive exact span duration from Unix nanosecond start/end timestamps when present.
        s_ns = obj.get("startTimeUnixNano")
        e_ns = obj.get("endTimeUnixNano")
        if s_ns is not None and e_ns is not None:
            try:
                diff_ns = float(int(e_ns) - int(s_ns))
                if diff_ns >= 0:
                    out.add(diff_ns)
                    out.add(diff_ns / 1e3)
                    out.add(diff_ns / 1e6)
                    out.add(diff_ns / 1e9)
            except (TypeError, ValueError):
                pass
        for k, v in obj.items():
            if k in ("durationNanos", "duration_ns") and v is not None:
                try:
                    dn = float(v)
                    if math.isfinite(dn) and dn >= 0:
                        out.add(dn)
                        out.add(dn / 1e3)
                        out.add(dn / 1e6)
                        out.add(dn / 1e9)
                except (TypeError, ValueError):
                    pass
            _collect_numbers_from_obj(v, out)


def _extract_evidence_numbers(text: str) -> set[float]:
    out: set[float] = set()
    stripped = text.strip()
    if stripped.startswith(("{", "[")):
        try:
            parsed = json.loads(stripped)
        except ValueError:
            parsed = None
        if parsed is not None:
            _collect_numbers_from_obj(parsed, out)
            return out
    for m in _NUMBER_TOKEN_RE.finditer(_HEX_ID_LONG_RE.sub(" ", text)):
        try:
            fv = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        if math.isfinite(fv):
            out.add(fv)
    return out


def _mask_non_metric_text(text: str) -> str:
    s = _URL_RE.sub(" ", text)
    s = _INLINE_CODE_QUERY_RE.sub(" ", s)
    s = _HEX_ID_LONG_RE.sub(" ", s)
    s = _ISO_TS_RE.sub(" ", s)
    s = _CLOCK_TIME_RE.sub(" ", s)
    s = _SEMVER_RE.sub(" ", s)
    s = _QUANTILE_LABEL_RE.sub(" ", s)
    s = _WINDOW_PHRASE_RE.sub(" ", s)
    s = _BRACKET_RANGE_RE.sub(" ", s)
    s = _SHORT_WINDOW_TOKEN_RE.sub(" ", s)
    s = _LIST_PREFIX_RE.sub(" ", s)
    s = _PORT_COLON_RE.sub(" ", s)
    s = _STRUCTURAL_LABEL_RE.sub(" ", s)
    s = _HYPHEN_ID_WITH_DIGITS_RE.sub(" ", s)
    return s


def _is_ignorable_integer(val: float, raw_num: str, unit: str | None) -> bool:
    is_int_text = "." not in raw_num and "e" not in raw_num.lower()
    if unit:
        norm_unit = _TIME_UNIT_NORMALIZE.get(unit.lower(), unit.lower())
        if norm_unit in ("%", "ms", "us", "ns", "s"):
            # Only ignore literal zero (e.g. "0 errors" / "0 ms" / "0%").
            return val == 0.0
    if not is_int_text:
        return False
    iv = int(round(val))
    if 0 <= iv <= 10:
        return True
    if iv in _HTTP_STATUS_CODES:
        return True
    if 1970 <= iv <= 2099:
        return True
    return False


def _numbers_match(cand: float, ref: float, *, is_int_text: bool) -> bool:
    if not (math.isfinite(cand) and math.isfinite(ref)):
        return False
    if math.isclose(cand, ref, rel_tol=0.02, abs_tol=0.01):
        return True
    if is_int_text and abs(cand) >= 10.0 and abs(cand - ref) <= 0.5 + 1e-9:
        return True
    return False


def _candidate_grounded(
    val: float,
    raw_num: str,
    unit: str | None,
    evidence_nums: set[float],
    prompt_nums: set[float],
) -> bool:
    is_int_text = "." not in raw_num and "e" not in raw_num.lower()
    for pval in prompt_nums:
        if math.isclose(val, pval, rel_tol=0.005, abs_tol=0.01):
            return True

    norm_unit = _TIME_UNIT_NORMALIZE.get(unit.lower(), unit.lower()) if unit else None
    candidates: list[float] = [val]
    if norm_unit == "ms":
        candidates.extend([val / 1e3, val * 1e3, val * 1e6])
    elif norm_unit == "s":
        candidates.extend([val * 1e3, val * 1e6, val * 1e9])
    elif norm_unit == "us":
        candidates.extend([val * 1e3, val / 1e3, val / 1e6])
    elif norm_unit == "ns":
        candidates.extend([val / 1e3, val / 1e6, val / 1e9])
    elif norm_unit == "%":
        # Allow ratio -> percentage (0.089 -> 8.9%).
        candidates.append(val / 100.0)
    elif norm_unit is None and 0.0 < abs(val) <= 1.5:
        # Allow percentage -> ratio (8.9 -> 0.089).
        candidates.append(val * 100.0)

    for cval in candidates:
        c_is_int = is_int_text and (cval == val)
        for ref in evidence_nums:
            if _numbers_match(cval, ref, is_int_text=c_is_int):
                return True
    return False


def _extract_cited_numbers(text: str) -> list[tuple[str, float, str, str | None]]:
    """Return ``(display_token, float_val, raw_num, unit)`` for checkable numbers in ``text``."""
    cleaned = _mask_non_metric_text(text)
    extracted: list[tuple[str, float, str, str | None]] = []
    consumed_spans: list[tuple[int, int]] = []

    for rm in _RANGE_WITH_UNIT_RE.finditer(cleaned):
        unit = rm.group(3)
        for grp in (1, 2):
            raw = rm.group(grp).replace(",", "")
            try:
                val = float(raw)
            except ValueError:
                continue
            disp = f"{rm.group(grp)}{unit}"
            extracted.append((disp, val, raw, unit))
        consumed_spans.append(rm.span())

    for m in _NUMBER_TOKEN_RE.finditer(cleaned):
        if any(s <= m.start() < e for s, e in consumed_spans):
            continue
        raw = m.group(1).replace(",", "")
        unit = m.group(2)
        try:
            val = float(raw)
        except ValueError:
            continue
        disp = m.group(0).strip()
        extracted.append((disp, val, raw, unit))
    return extracted


def check_grounding(
    messages: Sequence[dict[str, Any]],
    assistant_text: str,
    *,
    check_numbers: bool = False,
) -> tuple[list[str], list[str]]:
    """Return ``(ungrounded_trace_ids, ungrounded_numbers)`` cited in ``assistant_text``.

    By default checks ONLY 32-char hex trace IDs (zero false positives on calculated ratios,
    quantile labels, or layout numbers). Set ``check_numbers=True`` to also audit cited numbers.
    """
    if not assistant_text or not assistant_text.strip():
        return [], []

    user_texts: list[str] = []
    tool_texts: list[str] = []
    for msg in messages:
        role = msg.get("role")
        if role == "user":
            user_texts.append(_strip_marker_block(_message_text(msg), RAG_MARKER))
        elif role == "tool":
            tool_texts.append(_strip_marker_block(_message_text(msg), RECOVERY_HINT_MARKER))

    evidence_trace_ids: set[str] = set()
    evidence_nums: set[float] = set()
    for ttxt in tool_texts:
        evidence_trace_ids.update(_extract_trace_ids(ttxt))
        if check_numbers:
            evidence_nums.update(_extract_evidence_numbers(ttxt))

    prompt_trace_ids: set[str] = set()
    prompt_nums: set[float] = set()
    for utxt in user_texts:
        prompt_trace_ids.update(_extract_trace_ids(utxt))
        if check_numbers:
            u_clean = _WINDOW_PHRASE_RE.sub(" ", _SHORT_WINDOW_TOKEN_RE.sub(" ", _HEX_ID_LONG_RE.sub(" ", _ISO_TS_RE.sub(" ", utxt))))
            for m in _NUMBER_TOKEN_RE.finditer(u_clean):
                try:
                    fv = float(m.group(1).replace(",", ""))
                except ValueError:
                    continue
                if math.isfinite(fv):
                    prompt_nums.add(fv)

    cited_tids = sorted(_extract_trace_ids(assistant_text))
    ungrounded_tids = [
        tid for tid in cited_tids if tid not in evidence_trace_ids and tid not in prompt_trace_ids
    ]

    if not check_numbers:
        return ungrounded_tids, []

    ungrounded_nums: list[str] = []
    seen_disp: set[str] = set()
    for disp, val, raw_num, unit in _extract_cited_numbers(assistant_text):
        if _is_ignorable_integer(val, raw_num, unit):
            continue
        if disp in seen_disp:
            continue
        if not _candidate_grounded(val, raw_num, unit, evidence_nums, prompt_nums):
            ungrounded_nums.append(disp)
            seen_disp.add(disp)

    return ungrounded_tids, ungrounded_nums


# ---------------------------------------------------------------------------
# Concise feedback message formatters
# ---------------------------------------------------------------------------


def format_dashboard_feedback(issues: Sequence[str]) -> str:
    payload = {
        "status": "blocked_by_guardrail",
        "guardrail": "dashboard_write",
        "issues": list(issues),
        "action": (
            "Fix every issue above before saving: preserve all existing panel IDs (including nested rows), "
            "keep valid non-overlapping gridPos with 0 <= x, 0 <= y, w > 0, h > 0, x + w <= 24, and replace "
            "bare instant max/min/avg() in stat/gauge/bargauge or ratio panels with *_over_time(...[$__range]) "
            "or rate(...[$__range])."
        ),
    }
    return json.dumps(payload, ensure_ascii=False)


def format_loop_breaker_feedback(tool_name: str) -> str:
    payload = {
        "status": "blocked_by_guardrail",
        "guardrail": "loop_breaker",
        "tool": tool_name,
        "message": (
            f"Duplicate call to '{tool_name}' with identical arguments to a recent turn was blocked. "
            "Reuse the previous tool result already in context, or change the query/parameters to inspect new evidence."
        ),
    }
    return json.dumps(payload, ensure_ascii=False)


def format_deferred_sibling_feedback() -> str:
    return json.dumps(
        {
            "status": "deferred",
            "message": "Not executed because another tool call in the same turn was intercepted by a guardrail; re-emit if still needed.",
        },
        ensure_ascii=False,
    )


def format_loki_truncation_feedback(reason: str) -> str:
    return (
        f"[Self-Verification Required] Prior raw Loki log query likely hit truncation/limit ({reason}). "
        "Before stating exact counts, totals, sums, or peak numeric values, run a LogQL metric aggregation query "
        "over the full time window (for example: sum(count_over_time({label=\"val\"}[window])) or "
        "max_over_time({label=\"val\"} | json | unwrap <field> [window])). "
        "If exact numbers are not needed, revise the answer to be purely qualitative and explicitly note the sample was truncated."
    )


def format_grounding_feedback(trace_ids: Sequence[str], numbers: Sequence[str]) -> str:
    parts: list[str] = []
    if trace_ids:
        shown = ", ".join(trace_ids[:6])
        parts.append(f"unverified 32-char trace ID(s): {shown}")
    if numbers:
        shown_n = ", ".join(numbers[:8])
        parts.append(f"unverified number(s): {shown_n}")
    detail = "; ".join(parts)
    if trace_ids and not numbers:
        return (
            f"[Self-Verification Required] Draft answer cites {detail} not found in prior tool outputs. "
            "Copy a valid trace ID directly from prior tool output, or run a new trace search with changed filters "
            "— do not repeat an identical tool call. Otherwise remove the unverified trace ID."
        )
    return (
        f"[Self-Verification Required] Draft answer contains claims not found in prior tool outputs ({detail}). "
        "Copy verified trace IDs/values directly from prior tool outputs, or query with changed filters "
        "— do not repeat an identical tool call. Remove or correct any unverified claim before answering."
    )
