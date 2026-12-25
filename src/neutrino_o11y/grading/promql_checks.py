"""Deterministic PromQL syntax, AST, and execution checks."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from neutrino_o11y.grading.schema import CheckResult

try:
    import promql_parser  # type: ignore[import-untyped]

    _HAS_PROMQL_PARSER = True
except Exception:  # pragma: no cover - fallback when wheel absent
    promql_parser = None
    _HAS_PROMQL_PARSER = False


_KNOWN_FUNCTIONS = {
    "rate",
    "irate",
    "increase",
    "delta",
    "idelta",
    "deriv",
    "histogram_quantile",
    "histogram_count",
    "histogram_sum",
    "histogram_fraction",
    "abs",
    "absent",
    "absent_over_time",
    "ceil",
    "clamp",
    "clamp_max",
    "clamp_min",
    "changes",
    "floor",
    "label_replace",
    "label_join",
    "ln",
    "log2",
    "log10",
    "predict_linear",
    "resets",
    "round",
    "scalar",
    "sort",
    "sort_desc",
    "sqrt",
    "time",
    "timestamp",
    "vector",
    "avg_over_time",
    "min_over_time",
    "max_over_time",
    "sum_over_time",
    "count_over_time",
    "quantile_over_time",
    "stddev_over_time",
    "stdvar_over_time",
    "last_over_time",
}

_KNOWN_AGGREGATORS = {
    "sum",
    "min",
    "max",
    "avg",
    "group",
    "stddev",
    "stdvar",
    "count",
    "count_values",
    "bottomk",
    "topk",
    "quantile",
    "limitk",
    "limit_ratio",
}

_MATCHER_RE = re.compile(
    r'([a-zA-Z_:][a-zA-Z0-9_:]*)\s*(=~|!~|!=|=)\s*"((?:\\.|[^"\\])*)"'
)
_SELECTOR_RE = re.compile(
    r"([a-zA-Z_:][a-zA-Z0-9_:]*)\s*(?:\{([^}]*)\})?"
)
_FUNC_CALL_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(")
_GROUPING_RE = re.compile(r"\b(by|without)\s*\(([^)]*)\)")
_RANGE_RE = re.compile(r"\[\s*(\d+[smhdwy])\s*\]")
_METRIC_TOKEN_EXCLUDE = (
    _KNOWN_FUNCTIONS
    | _KNOWN_AGGREGATORS
    | {"by", "without", "on", "ignoring", "group_left", "group_right", "bool", "offset", "and", "or", "unless"}
)


@dataclass
class PromQLInfo:
    """Extracted structural properties of a PromQL expression."""

    query: str
    valid: bool
    parser_backend: str
    error: str | None = None
    metrics: set[str] = field(default_factory=set)
    functions: set[str] = field(default_factory=set)
    aggregators: set[str] = field(default_factory=set)
    labels: dict[str, set[str]] = field(default_factory=dict)
    matchers: list[tuple[str, str, str]] = field(default_factory=list)
    grouping_labels: set[str] = field(default_factory=set)
    ranges: list[str] = field(default_factory=list)


def _check_balanced(query: str) -> str | None:
    """Lightweight delimiter & string balance check for fallback parsing."""
    stack: list[str] = []
    pairs = {")": "(", "}": "{", "]": "["}
    in_quote: str | None = None
    escaped = False
    for ch in query:
        if escaped:
            escaped = False
            continue
        if in_quote is not None:
            if ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in ('"', "'"):
            in_quote = ch
        elif ch in ("(", "{", "["):
            stack.append(ch)
        elif ch in (")", "}", "]"):
            if not stack or stack[-1] != pairs[ch]:
                return f"unmatched closing delimiter '{ch}'"
            stack.pop()
    if in_quote is not None:
        return f"unterminated string literal ({in_quote})"
    if stack:
        return f"unclosed delimiter '{stack[-1]}'"
    return None


def _extract_tokens_regex(query: str, info: PromQLInfo) -> None:
    """Populate PromQLInfo fields using deterministic regex scanning."""
    # Remove string literals before scanning for function/metric names
    scrubbed = re.sub(r'"(?:\\.|[^"\\])*"', '""', query)
    scrubbed_no_labels = re.sub(r"\{[^}]*\}", "{}", scrubbed)

    for m in _FUNC_CALL_RE.finditer(scrubbed_no_labels):
        name = m.group(1)
        if name in _KNOWN_FUNCTIONS:
            info.functions.add(name)
        elif name in _KNOWN_AGGREGATORS:
            info.aggregators.add(name)

    for m in _GROUPING_RE.finditer(scrubbed):
        raw_labels = m.group(2)
        for lbl in raw_labels.split(","):
            lbl = lbl.strip()
            if lbl:
                info.grouping_labels.add(lbl)

    for m in _RANGE_RE.finditer(scrubbed):
        info.ranges.append(m.group(1))

    # Extract label matchers inside {...}
    for brace_match in re.finditer(r"\{([^}]*)\}", query):
        inner = brace_match.group(1)
        for mm in _MATCHER_RE.finditer(inner):
            name, op, val = mm.group(1), mm.group(2), mm.group(3)
            if name == "__name__" and op == "=":
                info.metrics.add(val)
            else:
                info.matchers.append((name, op, val))
                info.labels.setdefault(name, set()).add(val)

    # Extract metric identifiers outside quotes, braces, and grouping parens
    cleaned = re.sub(r"\b(?:by|without|on|ignoring|group_left|group_right)\s*\([^)]*\)", "", scrubbed_no_labels)
    cleaned = re.sub(r"\[\s*\d+[smhdwy]\s*\]", "", cleaned)
    for m in re.finditer(r"\b([a-zA-Z_:][a-zA-Z0-9_:]*)\b", cleaned):
        tok = m.group(1)
        if tok.lower() in _METRIC_TOKEN_EXCLUDE:
            continue
        # Ignore bare numbers/durations or function call identifiers followed by '('
        end_pos = m.end()
        rest = cleaned[end_pos:].lstrip()
        if rest.startswith("("):
            continue
        if re.fullmatch(r"\d+[smhdwy]", tok):
            continue
        info.metrics.add(tok)


def _walk_promql_ast(node: Any, info: PromQLInfo, _seen: set[int] | None = None) -> None:
    """Best-effort recursive AST walker for promql_parser AST objects."""
    if node is None:
        return
    if _seen is None:
        _seen = set()
    obj_id = id(node)
    if obj_id in _seen:
        return
    _seen.add(obj_id)

    cls_name = type(node).__name__
    if cls_name == "VectorSelector":
        name = getattr(node, "name", None)
        if isinstance(name, str) and name:
            info.metrics.add(name)
        matchers_obj = getattr(node, "matchers", None)
        raw_matchers = (
            getattr(matchers_obj, "matchers", None)
            if hasattr(matchers_obj, "matchers")
            else matchers_obj
        )
        if isinstance(raw_matchers, (list, tuple)):
            for m in raw_matchers:
                m_name = getattr(m, "name", None)
                m_val = getattr(m, "value", None)
                m_type = str(getattr(m, "op", getattr(m, "match_type", "=")))
                if isinstance(m_name, str) and isinstance(m_val, str):
                    if m_name == "__name__" and m_type in ("=", "Equal", "MatchOp.Equal"):
                        info.metrics.add(m_val)
                    else:
                        info.labels.setdefault(m_name, set()).add(m_val)
                        info.matchers.append((m_name, m_type, m_val))
    elif cls_name == "Call":
        func = getattr(node, "func", None)
        func_name = getattr(func, "name", None) if func is not None else None
        if isinstance(func_name, str) and func_name:
            info.functions.add(func_name)
    elif cls_name == "AggregateExpr":
        op = getattr(node, "op", None)
        if op is not None:
            op_str = str(op).lower()
            for agg in _KNOWN_AGGREGATORS:
                if agg in op_str:
                    info.aggregators.add(agg)
                    break
        modifier = getattr(node, "modifier", None)
        if modifier is not None:
            for lbl in getattr(modifier, "labels", None) or []:
                if isinstance(lbl, str):
                    info.grouping_labels.add(lbl)
    elif cls_name == "MatrixSelector":
        rng = getattr(node, "range", None)
        if rng is not None:
            info.ranges.append(str(rng))

    # Traverse children generically
    if isinstance(node, (list, tuple)):
        for item in node:
            _walk_promql_ast(item, info, _seen)
        return
    for attr in ("expr", "lhs", "rhs", "args", "param", "vector_selector", "vs"):
        child = getattr(node, attr, None)
        if child is not None:
            _walk_promql_ast(child, info, _seen)


def extract_promql_info(query: str) -> PromQLInfo:
    """Parse and inspect a PromQL query using promql_parser (with fallback)."""
    q = (query or "").strip()
    if not q:
        return PromQLInfo(
            query=q,
            valid=False,
            parser_backend="empty",
            error="empty PromQL query",
        )

    if _HAS_PROMQL_PARSER and promql_parser is not None:
        try:
            ast = promql_parser.parse(q)
        except Exception as exc:
            return PromQLInfo(
                query=q,
                valid=False,
                parser_backend="promql_parser",
                error=str(exc),
            )
        info = PromQLInfo(query=q, valid=True, parser_backend="promql_parser")
        try:
            _walk_promql_ast(ast, info)
        except Exception:
            pass
        # Augment with regex extractor to guarantee completeness across bindings versions
        _extract_tokens_regex(q, info)
        return info

    # Pure-Python structural fallback
    balance_err = _check_balanced(q)
    if balance_err:
        return PromQLInfo(
            query=q,
            valid=False,
            parser_backend="fallback",
            error=balance_err,
        )
    if re.search(r"[,(\[]\s*$", q):
        return PromQLInfo(
            query=q,
            valid=False,
            parser_backend="fallback",
            error="unexpected end of PromQL expression",
        )
    info = PromQLInfo(query=q, valid=True, parser_backend="fallback")
    _extract_tokens_regex(q, info)
    return info


def validate_promql_syntax(query: str, name: str = "promql_syntax") -> CheckResult:
    """Validate PromQL syntax."""
    info = extract_promql_info(query)
    if not info.valid:
        return CheckResult(
            name=name,
            passed=False,
            message=f"Invalid PromQL ({info.parser_backend}): {info.error}",
            details={"query": query, "backend": info.parser_backend},
        )
    return CheckResult(
        name=name,
        passed=True,
        message=f"Valid PromQL ({info.parser_backend})",
        details={
            "query": query,
            "backend": info.parser_backend,
            "metrics": sorted(info.metrics),
            "functions": sorted(info.functions),
            "aggregators": sorted(info.aggregators),
        },
    )


def check_promql_query(
    query: str,
    *,
    required_functions: Sequence[str] = (),
    required_metrics: Sequence[str] = (),
    required_labels: dict[str, str] | None = None,
    required_grouping: Sequence[str] = (),
    forbidden_metrics: Sequence[str] = (),
    name: str = "promql_query",
) -> CheckResult:
    """Validate PromQL syntax and structural requirements."""
    info = extract_promql_info(query)
    if not info.valid:
        return CheckResult(
            name=name,
            passed=False,
            message=f"Invalid PromQL ({info.parser_backend}): {info.error}",
            details={"query": query},
        )

    issues: list[str] = []
    all_ops = info.functions | info.aggregators
    for fn in required_functions:
        if fn not in all_ops:
            issues.append(f"missing required function/aggregator '{fn}'")

    for metric in required_metrics:
        if metric not in info.metrics:
            issues.append(f"missing required metric '{metric}'")

    for metric in forbidden_metrics:
        if metric in info.metrics:
            issues.append(f"uses forbidden/nonexistent metric '{metric}'")

    if required_labels:
        for lbl, expected_val in required_labels.items():
            vals = info.labels.get(lbl, set())
            if expected_val == "*":
                if lbl not in info.labels:
                    issues.append(f"missing label matcher for '{lbl}'")
            elif not any(expected_val in v for v in vals):
                issues.append(f"missing label matcher {lbl}=~'{expected_val}'")

    for g in required_grouping:
        if g not in info.grouping_labels:
            issues.append(f"missing grouping label '{g}' in by/without clause")

    if issues:
        return CheckResult(
            name=name,
            passed=False,
            message="; ".join(issues),
            details={"query": query, "parsed_metrics": sorted(info.metrics), "parsed_ops": sorted(all_ops)},
        )

    return CheckResult(
        name=name,
        passed=True,
        message="PromQL satisfies all syntax and structural checks",
        details={"query": query, "parsed_metrics": sorted(info.metrics), "parsed_ops": sorted(all_ops)},
    )


def extract_numeric_samples(result: dict[str, Any]) -> list[float]:
    """Extract numeric float values from a query_prometheus response payload."""
    values: list[float] = []
    data = result.get("data", result)
    if isinstance(data, dict):
        items = data.get("result", [])
    elif isinstance(data, list):
        items = data
    else:
        return values
    for item in items:
        if not isinstance(item, dict):
            continue
        if "value" in item and isinstance(item["value"], (list, tuple)) and len(item["value"]) >= 2:
            try:
                values.append(float(item["value"][1]))
            except (TypeError, ValueError):
                pass
        elif "values" in item and isinstance(item["values"], list) and item["values"]:
            last = item["values"][-1]
            if isinstance(last, (list, tuple)) and len(last) >= 2:
                try:
                    values.append(float(last[1]))
                except (TypeError, ValueError):
                    pass
    return values


def check_promql_result(
    actual_value: float | dict[str, Any] | list[float],
    expected_value: float,
    *,
    rel_tol: float = 0.05,
    abs_tol: float = 0.01,
    name: str = "promql_value",
) -> CheckResult:
    """Compare an actual numeric PromQL value (or API response) against expected."""
    if isinstance(actual_value, dict):
        candidates = extract_numeric_samples(actual_value)
    elif isinstance(actual_value, list):
        candidates = [float(x) for x in actual_value]
    else:
        candidates = [float(actual_value)]

    if not candidates:
        return CheckResult(
            name=name,
            passed=False,
            message=f"No numeric samples returned (expected {expected_value})",
        )

    matched = any(
        math.isfinite(c) and math.isclose(c, expected_value, rel_tol=rel_tol, abs_tol=abs_tol)
        for c in candidates
    )
    if matched:
        return CheckResult(
            name=name,
            passed=True,
            message=f"Value matches expected {expected_value} (got {candidates})",
            details={"candidates": candidates, "expected": expected_value},
        )
    return CheckResult(
        name=name,
        passed=False,
        message=f"Expected ~{expected_value} (rel_tol={rel_tol}, abs_tol={abs_tol}), got {candidates}",
        details={"candidates": candidates, "expected": expected_value},
    )


def check_promql_against_store(
    query: str,
    store: Any,
    *,
    expected_value: float | None = None,
    rel_tol: float = 0.05,
    abs_tol: float = 0.02,
    name: str = "promql_execution",
) -> CheckResult:
    """Validate PromQL syntax and execute directly against a MockGrafanaMCP store."""
    syn = validate_promql_syntax(query, name=name)
    if not syn.passed:
        return syn
    res = store.execute_tool("query_prometheus", {"expr": query})
    if res.get("isError"):
        return CheckResult(
            name=name,
            passed=False,
            message=f"PromQL execution failed: {res.get('error', res)}",
            details={"query": query},
        )
    if expected_value is not None:
        return check_promql_result(
            res,
            expected_value,
            rel_tol=rel_tol,
            abs_tol=abs_tol,
            name=name,
        )
    samples = extract_numeric_samples(res)
    if not samples:
        return CheckResult(
            name=name,
            passed=False,
            message="PromQL executed successfully but returned empty result set",
            details={"query": query},
        )
    return CheckResult(
        name=name,
        passed=True,
        message=f"PromQL executed and returned {len(samples)} sample(s)",
        details={"query": query, "samples": samples},
    )
