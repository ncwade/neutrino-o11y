"""Deterministic LogQL and TraceQL parsers and structural validators."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

from neutrino_o11y.grading.schema import CheckResult

# --- LogQL ---

_LOGQL_METRIC_FUNCS = {
    "rate",
    "count_over_time",
    "bytes_over_time",
    "bytes_rate",
    "rate_counter",
    "avg_over_time",
    "sum_over_time",
    "min_over_time",
    "max_over_time",
    "stdvar_over_time",
    "stddev_over_time",
    "quantile_over_time",
    "first_over_time",
    "last_over_time",
    "absent_over_time",
}
_LOGQL_AGGREGATORS = {"sum", "avg", "min", "max", "count", "topk", "bottomk", "stddev", "stdvar"}
_LOGQL_PARSERS = {"json", "logfmt", "regexp", "pattern", "unpack"}
_LOGQL_LABEL_MATCHER_RE = re.compile(
    r'([a-zA-Z_][a-zA-Z0-9_]*)\s*(=~|!~|!=|=)\s*"((?:\\.|[^"\\])*)"'
)
_LOGQL_LINE_FILTER_RE = re.compile(r'(\|=|!=|\|~|!~)\s*"((?:\\.|[^"\\])*)"')
_LOGQL_UNWRAP_RE = re.compile(r"\|\s*unwrap\s+([a-zA-Z_][a-zA-Z0-9_]*)")
_LOGQL_RANGE_RE = re.compile(r"\[\s*(\d+[smhdwy])\s*\]")


@dataclass
class LogQLInfo:
    """Extracted structural properties of a LogQL query."""

    query: str
    valid: bool
    error: str | None = None
    stream_labels: dict[str, set[str]] = field(default_factory=dict)
    line_filters: list[tuple[str, str]] = field(default_factory=list)
    parsers: set[str] = field(default_factory=set)
    unwrap_field: str | None = None
    metric_functions: set[str] = field(default_factory=set)
    aggregators: set[str] = field(default_factory=set)
    ranges: list[str] = field(default_factory=list)


def _check_balanced_delims(query: str) -> str | None:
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
        if ch in ('"', "`"):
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


def parse_logql(query: str) -> LogQLInfo:
    """Deterministically parse and validate a LogQL query."""
    q = (query or "").strip()
    if not q:
        return LogQLInfo(query=q, valid=False, error="empty LogQL query")

    delim_err = _check_balanced_delims(q)
    if delim_err:
        return LogQLInfo(query=q, valid=False, error=delim_err)

    # Must contain a stream selector {...}
    brace_match = re.search(r"\{([^{}]*)\}", q)
    if not brace_match:
        return LogQLInfo(
            query=q,
            valid=False,
            error="LogQL query must include a stream selector '{label=\"value\"}'",
        )

    selector_body = brace_match.group(1).strip()
    if not selector_body:
        return LogQLInfo(
            query=q,
            valid=False,
            error="LogQL stream selector '{}' cannot be empty",
        )

    info = LogQLInfo(query=q, valid=True)
    # Validate matchers inside stream selector
    parts = [p.strip() for p in re.split(r",(?=(?:[^\"]*\"[^\"]*\")*[^\"]*$)", selector_body) if p.strip()]
    for part in parts:
        mm = _LOGQL_LABEL_MATCHER_RE.fullmatch(part)
        if not mm:
            return LogQLInfo(
                query=q,
                valid=False,
                error=f"invalid LogQL label matcher: {part!r}",
            )
        lbl, _op, val = mm.group(1), mm.group(2), mm.group(3)
        info.stream_labels.setdefault(lbl, set()).add(val)

    for lf in _LOGQL_LINE_FILTER_RE.finditer(q):
        info.line_filters.append((lf.group(1), lf.group(2)))

    for p in _LOGQL_PARSERS:
        if re.search(rf"\|\s*{p}\b", q):
            info.parsers.add(p)

    unwrap_m = _LOGQL_UNWRAP_RE.search(q)
    if unwrap_m:
        info.unwrap_field = unwrap_m.group(1)

    for fn in _LOGQL_METRIC_FUNCS:
        if re.search(rf"\b{fn}\s*\(", q):
            info.metric_functions.add(fn)
    for agg in _LOGQL_AGGREGATORS:
        if re.search(rf"\b{agg}\s*\(", q):
            info.aggregators.add(agg)
    for rm in _LOGQL_RANGE_RE.finditer(q):
        info.ranges.append(rm.group(1))

    # Metric functions require a range vector [duration]
    if info.metric_functions and not info.ranges:
        return LogQLInfo(
            query=q,
            valid=False,
            error="LogQL range function requires a range duration like [5m]",
        )

    return info


def validate_logql_syntax(query: str, name: str = "logql_syntax") -> CheckResult:
    """Validate LogQL syntax only."""
    info = parse_logql(query)
    if not info.valid:
        return CheckResult(name=name, passed=False, message=f"Invalid LogQL: {info.error}", details={"query": query})
    return CheckResult(
        name=name,
        passed=True,
        message="Valid LogQL query",
        details={
            "stream_labels": {k: sorted(v) for k, v in info.stream_labels.items()},
            "parsers": sorted(info.parsers),
            "metric_functions": sorted(info.metric_functions),
        },
    )


def check_logql_query(
    query: str,
    *,
    required_stream_labels: dict[str, str] | None = None,
    required_line_filters: Sequence[str] = (),
    required_parsers: Sequence[str] = (),
    required_functions: Sequence[str] = (),
    required_unwrap: str | None = None,
    name: str = "logql_query",
) -> CheckResult:
    """Validate LogQL syntax and structural assertions."""
    info = parse_logql(query)
    if not info.valid:
        return CheckResult(name=name, passed=False, message=f"Invalid LogQL: {info.error}", details={"query": query})

    issues: list[str] = []
    if required_stream_labels:
        for lbl, expected in required_stream_labels.items():
            vals = info.stream_labels.get(lbl, set())
            if expected == "*":
                if lbl not in info.stream_labels:
                    issues.append(f"missing stream label '{lbl}'")
            elif not any(expected in v for v in vals):
                issues.append(f"missing stream matcher {lbl}=\"{expected}\"")

    filter_texts = [t.lower() for _op, t in info.line_filters]
    for needle in required_line_filters:
        n_low = needle.lower()
        if not any(n_low in ft for ft in filter_texts) and n_low not in query.lower():
            issues.append(f"missing line filter containing '{needle}'")

    for parser in required_parsers:
        if parser not in info.parsers:
            issues.append(f"missing required parser '| {parser}'")

    all_funcs = info.metric_functions | info.aggregators
    for fn in required_functions:
        if fn not in all_funcs:
            issues.append(f"missing required function '{fn}'")

    if required_unwrap and info.unwrap_field != required_unwrap:
        issues.append(f"expected '| unwrap {required_unwrap}', got {info.unwrap_field!r}")

    if issues:
        return CheckResult(name=name, passed=False, message="; ".join(issues), details={"query": query})
    return CheckResult(name=name, passed=True, message="LogQL satisfies all checks", details={"query": query})


# --- TraceQL ---

_TRACEQL_INTRINSICS = {
    "status",
    "duration",
    "name",
    "kind",
    "rootName",
    "rootServiceName",
    "traceDuration",
    "statusMessage",
    "nestedSetLeft",
    "nestedSetRight",
    "nestedSetParent",
}
_TRACEQL_ATTR_RE = re.compile(
    r'((?:resource|span|event|link)\.[a-zA-Z0-9_.\-]+|'
    + "|".join(sorted(_TRACEQL_INTRINSICS, key=len, reverse=True))
    + r')\s*(=~|!~|!=|<=|>=|=|<|>)\s*("[^"]*"|\d+(?:\.\d+)?(?:ns|us|µs|ms|s|m|h)?|[a-zA-Z0-9_.\-]+)'
)
_TRACEQL_STRUCT_OPS = (">>", "<<", ">", "<", "~")


@dataclass
class TraceQLInfo:
    """Extracted structural properties of a TraceQL query."""

    query: str
    valid: bool
    error: str | None = None
    intrinsics: set[str] = field(default_factory=set)
    attributes: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    structural_ops: set[str] = field(default_factory=set)
    status_values: set[str] = field(default_factory=set)
    has_duration_comparison: bool = False
    duration_constraints: list[tuple[str, str]] = field(default_factory=list)


def parse_traceql(query: str) -> TraceQLInfo:
    """Deterministically parse and validate a TraceQL query."""
    q = (query or "").strip()
    if not q:
        return TraceQLInfo(query=q, valid=False, error="empty TraceQL query")

    delim_err = _check_balanced_delims(q)
    if delim_err:
        return TraceQLInfo(query=q, valid=False, error=delim_err)

    spansets = re.findall(r"\{([^{}]*)\}", q)
    if not spansets:
        return TraceQLInfo(
            query=q,
            valid=False,
            error="TraceQL query must contain at least one spanset '{ ... }'",
        )

    info = TraceQLInfo(query=q, valid=True)

    # Check structural operators *outside* braces
    outside = re.sub(r"\{[^{}]*\}", " SPANSET ", q)
    for op in (">>", "<<", "~"):
        if op in outside:
            info.structural_ops.add(op)
    # Single > or < between spansets (excluding >> / <<)
    outside_single = outside.replace(">>", "  ").replace("<<", "  ")
    if ">" in outside_single:
        info.structural_ops.add(">")
    if "<" in outside_single:
        info.structural_ops.add("<")

    found_any_clause = False
    for body in spansets:
        b = body.strip()
        if not b:
            return TraceQLInfo(
                query=q,
                valid=False,
                error="empty spanset '{}' is invalid in TraceQL (use conditions inside braces)",
            )
        # Split on && or || outside quotes
        matches = list(_TRACEQL_ATTR_RE.finditer(b))
        if not matches:
            return TraceQLInfo(
                query=q,
                valid=False,
                error=f"unrecognized condition in TraceQL spanset: {b!r}",
            )
        found_any_clause = True
        for m in matches:
            field_name, op, raw_val = m.group(1), m.group(2), m.group(3)
            val = raw_val.strip('"')
            if field_name in _TRACEQL_INTRINSICS:
                info.intrinsics.add(field_name)
                if field_name == "status":
                    info.status_values.add(val)
                if field_name in ("duration", "traceDuration") and op in (">", ">=", "<", "<=", "="):
                    info.has_duration_comparison = True
                    info.duration_constraints.append((op, val))
            info.attributes.setdefault(field_name, []).append((op, val))

    if not found_any_clause:
        return TraceQLInfo(query=q, valid=False, error="no valid TraceQL predicates found")

    return info


def validate_traceql_syntax(query: str, name: str = "traceql_syntax") -> CheckResult:
    """Validate TraceQL syntax only."""
    info = parse_traceql(query)
    if not info.valid:
        return CheckResult(name=name, passed=False, message=f"Invalid TraceQL: {info.error}", details={"query": query})
    return CheckResult(
        name=name,
        passed=True,
        message="Valid TraceQL query",
        details={
            "intrinsics": sorted(info.intrinsics),
            "attributes": sorted(info.attributes.keys()),
            "structural_ops": sorted(info.structural_ops),
        },
    )


def check_traceql_query(
    query: str,
    *,
    required_intrinsics: Sequence[str] = (),
    required_attributes: dict[str, str] | None = None,
    required_structural_ops: Sequence[str] = (),
    require_duration_comparison: bool = False,
    required_status: str | None = None,
    name: str = "traceql_query",
) -> CheckResult:
    """Validate TraceQL syntax and structural requirements."""
    info = parse_traceql(query)
    if not info.valid:
        return CheckResult(name=name, passed=False, message=f"Invalid TraceQL: {info.error}", details={"query": query})

    issues: list[str] = []
    for intr in required_intrinsics:
        if intr not in info.intrinsics:
            issues.append(f"missing required intrinsic '{intr}'")

    if required_status and required_status not in info.status_values:
        issues.append(f"missing status={required_status}")

    if require_duration_comparison and not info.has_duration_comparison:
        issues.append("missing duration comparison (e.g. duration > 500ms)")

    if required_attributes:
        for attr, expected in required_attributes.items():
            preds = info.attributes.get(attr, [])
            if expected == "*":
                if not preds:
                    issues.append(f"missing attribute predicate for '{attr}'")
            elif not any(expected in v for _op, v in preds):
                issues.append(f"missing attribute predicate {attr}=\"{expected}\"")

    for op in required_structural_ops:
        if op not in info.structural_ops:
            issues.append(f"missing required structural operator '{op}'")

    if issues:
        return CheckResult(name=name, passed=False, message="; ".join(issues), details={"query": query})
    return CheckResult(name=name, passed=True, message="TraceQL satisfies all checks", details={"query": query})
