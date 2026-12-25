"""Curated observability knowledge base for PromQL, LogQL, TraceQL, Dashboards, and Grafana MCP."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class KnowledgeChunk:
    """A compact, high-signal observability reference chunk."""

    id: str
    domain: str  # promql | logql | traceql | dashboard | mcp | error_recovery
    title: str
    content: str
    keywords: tuple[str, ...] = field(default_factory=tuple)
    is_recovery: bool = False
    error_patterns: tuple[str, ...] = field(default_factory=tuple)


DEFAULT_CHUNKS: tuple[KnowledgeChunk, ...] = (
    # --- PromQL ---
    KnowledgeChunk(
        id="promql-rate-irate-increase",
        domain="promql",
        title="PromQL: rate, irate, and increase",
        content=(
            "Use rate(counter[5m]) for per-second average over the window (smooth, safe for alerts/graphs). "
            "Use irate(counter[5m]) only for volatile fast-moving dashboards (last 2 samples). "
            "Use increase(counter[1h]) for total count increase over the window (extrapolated). "
            "NEVER apply rate()/irate()/increase() to gauges; use avg_over_time(gauge[5m]) or max_over_time(gauge[5m]). "
            "Window should be at least 4x the scrape interval (typically [5m] for 15s-60s scrapes)."
        ),
        keywords=("promql", "rate", "irate", "increase", "counter", "gauge", "range vector", "avg_over_time"),
    ),
    KnowledgeChunk(
        id="promql-histogram-quantile",
        domain="promql",
        title="PromQL: histogram_quantile and bucket aggregation",
        content=(
            "Latency percentiles from classic histograms require rate() on _bucket and MUST preserve the `le` label:\n"
            "  histogram_quantile(0.99, sum by (le) (rate(http_request_duration_seconds_bucket{service=\"web\"}[5m])))\n"
            "To compute per-route or per-service p99:\n"
            "  histogram_quantile(0.99, sum by (le, route) (rate(http_request_duration_seconds_bucket[5m])))\n"
            "If `le` is dropped by `sum(...)` without `le`, histogram_quantile returns NaN. "
            "For averages from histograms, divide _sum rate by _count rate: "
            "sum(rate(metric_sum[5m])) / sum(rate(metric_count[5m]))."
        ),
        keywords=("promql", "histogram_quantile", "histogram", "percentile", "p99", "p95", "p50", "latency", "le", "bucket"),
    ),
    KnowledgeChunk(
        id="promql-matchers-aggregation",
        domain="promql",
        title="PromQL: Label matchers and by/without aggregation",
        content=(
            "Label matchers: `=` exact, `!=` not equal, `=~` RE2 full-match regex, `!~` negated regex. "
            "Example: http_requests_total{status=~\"5..\", job!=\"healthcheck\"}.\n"
            "Aggregations: `sum`, `avg`, `min`, `max`, `count`, `topk(k, expr)`, `bottomk(k, expr)`. "
            "Use `by (label1, label2)` to keep only listed labels; `without (instance, pod)` to drop noisy labels. "
            "Place `by (...)` before or after the aggregation parens: `sum by (service) (rate(m[5m]))`."
        ),
        keywords=("promql", "label", "matcher", "regex", "by", "without", "sum", "topk", "bottomk", "aggregation"),
    ),
    KnowledgeChunk(
        id="promql-ratios-matching",
        domain="promql",
        title="PromQL: Error ratios and vector matching",
        content=(
            "Error ratio pattern (clamp/protect against missing series):\n"
            "  sum by (service) (rate(http_requests_total{status=~\"5..\"}[5m]))\n"
            "  / sum by (service) (rate(http_requests_total[5m]))\n"
            "If numerator may be empty (0 errors), use `or on (service) (0 * denom)` or `clamp_min(denom, 1)`. "
            "For mismatched label sets in binary ops use `on (k1, k2)` or `ignoring (k)`, "
            "plus `group_left(extra_label)` (many-to-one) or `group_right(extra_label)` (one-to-many). "
            "Multiply ratio by 100 only when expressing percentage."
        ),
        keywords=("promql", "ratio", "error rate", "division", "vector matching", "on", "ignoring", "group_left", "group_right", "percentage"),
    ),
    KnowledgeChunk(
        id="promql-recording-rules-pitfalls",
        domain="promql",
        title="PromQL: Recording rules and common pitfalls",
        content=(
            "Recording rule naming convention: `level:metric:operations` (e.g. `service:http_requests:rate5m`). "
            "Common pitfalls:\n"
            "1. Using bare metric name with `[5m]` without an aggregator/rate function (range vector error).\n"
            "2. Forgetting quotes around label values (`{status=500}` invalid; use `{status=\"500\"}`).\n"
            "3. Guessing metric names instead of calling list_prometheus_metric_names first.\n"
            "4. Mixing seconds and milliseconds or failing to handle NaN/Inf (`clamp_max`, `> 0`).\n"
            "5. Using `count_over_time` on counters instead of `rate`/`increase`."
        ),
        keywords=("promql", "recording rule", "pitfall", "syntax", "quotes", "range vector", "instant vector", "nan"),
    ),
    # --- LogQL ---
    KnowledgeChunk(
        id="logql-selectors-filters",
        domain="logql",
        title="LogQL: Stream selectors and line filters",
        content=(
            "Start with a stream selector in braces using indexed labels (never empty `{}`):\n"
            "  {service=\"web\", env=\"prod\"}\n"
            "Chain line filters BEFORE parsers for performance:\n"
            "  |= \"error\"   (contains substring)\n"
            "  != \"health\"  (does not contain)\n"
            "  |~ \"(?i)timeout|refused\"  (regex match)\n"
            "  !~ \"debug|trace\"          (regex exclude)\n"
            "Discover valid stream labels with list_loki_label_names before querying."
        ),
        keywords=("logql", "loki", "stream selector", "line filter", "logs", "regex", "contains"),
    ),
    KnowledgeChunk(
        id="logql-parsers-labels",
        domain="logql",
        title="LogQL: Parsers (json, logfmt, regexp, pattern) and label filters",
        content=(
            "Extract structured fields after line filters:\n"
            "  {app=\"worker\"} | json | level=\"error\" | status >= 500\n"
            "  {app=\"worker\"} | logfmt | duration > 500ms\n"
            "  {app=\"worker\"} | regexp \"user=(?P<user>\\w+) code=(?P<code>\\d+)\"\n"
            "  {app=\"worker\"} | pattern `<ip> - <_> \"<method> <path> <_>\" <status> <_>`\n"
            "Label filters MUST come AFTER the parser stage. Use `duration > 1s` for durations, "
            "numeric operators (`==`, `!=`, `>`, `>=`, `<`, `<=`) for numbers, and quotes for strings."
        ),
        keywords=("logql", "loki", "json", "logfmt", "regexp", "pattern", "parser", "label filter", "duration", "status"),
    ),
    KnowledgeChunk(
        id="logql-metrics-unwrap",
        domain="logql",
        title="LogQL: Metric queries and unwrap",
        content=(
            "Log metric queries require a range selector `[5m]` after the log pipeline:\n"
            "  sum by (service) (count_over_time({env=\"prod\"} |= \"error\" [5m]))\n"
            "  sum by (service) (rate({env=\"prod\"} | json | level=\"error\" [5m]))\n"
            "To aggregate numeric values inside logs, use `| unwrap field`:\n"
            "  avg_over_time({app=\"worker\"} | json | unwrap latency_ms [5m])\n"
            "  quantile_over_time(0.95, {app=\"worker\"} | json | unwrap duration_s [5m]) by (route)\n"
            "Filter out `__error__=\"\"` when json/logfmt parsing sees mixed lines."
        ),
        keywords=("logql", "loki", "count_over_time", "rate", "unwrap", "avg_over_time", "quantile_over_time", "sum_over_time", "metric query"),
    ),
    KnowledgeChunk(
        id="logql-pitfalls",
        domain="logql",
        title="LogQL: Common pitfalls and formatting",
        content=(
            "Common LogQL mistakes:\n"
            "1. Using PromQL-style selector without quotes or omitting the stream selector altogether.\n"
            "2. Placing `| status=500` before `| json` or `| logfmt`.\n"
            "3. Wrapping a log query in `rate(...)` without `[5m]` range duration.\n"
            "4. Using `sum(...)` directly on a log stream instead of `count_over_time`/`rate`/`bytes_over_time`.\n"
            "5. Using `=` instead of `|=` for substring line matching. Use `| line_format \"{{.msg}}\"` to reshape output."
        ),
        keywords=("logql", "loki", "pitfall", "syntax", "range", "line_format", "error"),
    ),
    # --- TraceQL ---
    KnowledgeChunk(
        id="traceql-basics-intrinsics",
        domain="traceql",
        title="TraceQL: Span selectors, intrinsics, and scopes",
        content=(
            "TraceQL queries are enclosed in braces `{ ... }`:\n"
            "  { status = error }\n"
            "  { resource.service.name = \"frontend\" && status = error }\n"
            "  { span.http.status_code >= 500 && duration > 500ms }\n"
            "Key intrinsics: `status` (`ok`, `error`, `unset` - unquoted!), `duration` (`100ms`, `2s`), "
            "`name` (span name string), `kind` (`server`, `client`, `internal`, `producer`, `consumer`), `rootServiceName`. "
            "Scope attributes explicitly with `resource.` (service/k8s) or `span.` (http/db/rpc)."
        ),
        keywords=("traceql", "tempo", "trace", "span", "status=error", "duration", "intrinsic", "resource.service.name", "kind"),
    ),
    KnowledgeChunk(
        id="traceql-structural-ops",
        domain="traceql",
        title="TraceQL: Structural operators (>>, >, &&, ||) and chaining",
        content=(
            "Combine span selectors with structural operators to match parent/child call paths:\n"
            "  { resource.service.name = \"frontend\" } >> { status = error }\n"
            "    (`>>` descendant anywhere below; `>` direct child)\n"
            "  { resource.service.name = \"frontend\" } && { resource.service.name = \"db\" && duration > 200ms }\n"
            "    (`&&` same trace contains both spans; `||` either matches)\n"
            "  { resource.service.name = \"frontend\" } !>> { status = error }\n"
            "Use `select(span.http.status_code, resource.service.name)` to return specific fields. "
            "Always follow search_traces with get_trace(trace_id) to inspect exact error messages and span timings."
        ),
        keywords=("traceql", "tempo", "structural", "descendant", ">>", "&&", "child", "select", "get_trace", "search_traces"),
    ),
    KnowledgeChunk(
        id="traceql-pitfalls",
        domain="traceql",
        title="TraceQL: Common syntax pitfalls",
        content=(
            "Common TraceQL mistakes:\n"
            "1. Quoting intrinsics like `status=\"error\"` (prefer unquoted `status=error`).\n"
            "2. Missing units on duration (`duration > 500` invalid; use `duration > 500ms` or `duration > 1s`).\n"
            "3. Using `=` for partial/regex matching; use `=~` (e.g. `name =~ \"GET /api/.*\"`).\n"
            "4. Filtering by `http.status_code` as a string instead of integer (`>= 500`).\n"
            "5. Confusing `>>` (descendant span) with `&&` (two conditions in the same span or trace)."
        ),
        keywords=("traceql", "tempo", "pitfall", "syntax", "duration", "status", "regex", "http.status_code"),
    ),
    # --- Grafana Dashboard JSON ---
    KnowledgeChunk(
        id="dashboard-schema-core",
        domain="dashboard",
        title="Grafana Dashboard JSON: Core schema and gridPos",
        content=(
            "A valid Grafana dashboard JSON requires: `title`, `uid` (stable string, max 40 chars), "
            "`schemaVersion` (e.g. 39), `timezone` (\"browser\" or \"utc\"), `time` (`{\"from\": \"now-1h\", \"to\": \"now\"}`), "
            "`panels` (list), and optional `templating` (`{\"list\": [...]}`), `tags`.\n"
            "Each panel needs unique integer `id`, `type` (`timeseries`, `stat`, `gauge`, `table`, `logs`, `barchart`, `heatmap`), "
            "`title`, `gridPos` (`{\"x\": 0, \"y\": 0, \"w\": 12, \"h\": 8}`), `datasource`, and `targets`.\n"
            "The grid is 24 columns wide (`x + w <= 24`). Prevent panel overlaps by advancing `y` after filling a row."
        ),
        keywords=("dashboard", "grafana", "json", "schema", "gridpos", "panels", "uid", "title", "overlap", "layout"),
    ),
    KnowledgeChunk(
        id="dashboard-targets-datasources",
        domain="dashboard",
        title="Grafana Dashboard JSON: Targets, datasources, and units",
        content=(
            "Always look up exact datasource UIDs via list_datasources before writing panels:\n"
            "  \"datasource\": {\"type\": \"prometheus\", \"uid\": \"<exact-uid>\"}\n"
            "Each item in `targets` needs `refId` (\"A\", \"B\", ...), `expr` (valid PromQL/LogQL), "
            "`datasource` matching panel type, and optional `legendFormat` (e.g. \"{{service}}\").\n"
            "Common `fieldConfig.defaults.unit` values: `short`, `percentunit` (0-1), `percent` (0-100), "
            "`s` (seconds), `ms` (milliseconds), `bytes`, `decbytes`, `reqps`, `ops`, `Bps`."
        ),
        keywords=("dashboard", "grafana", "targets", "datasource", "uid", "expr", "refid", "fieldconfig", "unit", "legendformat"),
    ),
    KnowledgeChunk(
        id="dashboard-thresholds-variables",
        domain="dashboard",
        title="Grafana Dashboard JSON: Thresholds and template variables",
        content=(
            "Configure thresholds under `fieldConfig.defaults.thresholds`:\n"
            "  {\"mode\": \"absolute\", \"steps\": [{\"color\": \"green\", \"value\": null}, "
            "{\"color\": \"yellow\", \"value\": 0.01}, {\"color\": \"red\", \"value\": 0.05}]}\n"
            "Base step MUST have `\"value\": null` and steps sorted ascending.\n"
            "Template variable example in `templating.list`:\n"
            "  {\"name\": \"service\", \"type\": \"query\", \"datasource\": {\"type\": \"prometheus\", \"uid\": \"prom\"}, "
            "\"query\": \"label_values(http_requests_total, service)\", \"multi\": true, \"includeAll\": true}\n"
            "Reference variables in PromQL with `service=~\"$service\"`."
        ),
        keywords=("dashboard", "grafana", "thresholds", "fieldconfig", "steps", "templating", "variable", "label_values"),
    ),
    KnowledgeChunk(
        id="dashboard-checklist",
        domain="dashboard",
        title="Grafana Dashboard JSON: Pre-flight checklist",
        content=(
            "Before calling `update_dashboard`, verify every panel has:\n"
            "- Unique integer `id`, `title`, and `type` (e.g. `timeseries`, `stat`, `table`, `logs`).\n"
            "- Non-overlapping `gridPos: {\"x\", \"y\", \"w\", \"h\"}` on a 24-col grid (`x + w <= 24`; advance `y` per row).\n"
            "- Valid `datasource.uid` copied verbatim from `list_datasources` (both panel and target).\n"
            "- `fieldConfig.defaults.unit` (e.g. `percentunit`, `s`, `ms`, `reqps`, `bytes`) and ascending `thresholds.steps` starting with `\"value\": null`.\n"
            "- Valid `targets[].expr` and unique `refId` (`\"A\"`, `\"B\"`, ...).\n"
            "Emit concise JSON directly to `update_dashboard` without verbose prose or redundant tool calls."
        ),
        keywords=("dashboard", "grafana", "checklist", "update_dashboard", "gridpos", "overlap", "datasource", "uid", "unit", "thresholds", "concise", "json"),
    ),
    # --- MCP Tool-Use Playbooks ---
    KnowledgeChunk(
        id="mcp-discovery-first",
        domain="mcp",
        title="Grafana MCP Playbook: Discovery-first workflow",
        content=(
            "NEVER guess datasource UIDs, metric names, or label names.\n"
            "1. Call `list_datasources` to get exact UIDs and types (prometheus, loki, tempo).\n"
            "2. For metrics: call `list_prometheus_metric_names` (and `list_prometheus_label_values` for exact label values).\n"
            "3. For logs: call `list_loki_label_names` before writing LogQL stream selectors.\n"
            "4. For dashboards: call `get_dashboard_by_uid` before `update_dashboard` to preserve existing UID, panels, and metadata.\n"
            "5. Always ground final answers in actual tool output values (exact numbers, timestamps, error messages, trace IDs)."
        ),
        keywords=("mcp", "grafana", "discovery", "list_datasources", "list_prometheus_metric_names", "list_loki_label_names", "workflow"),
    ),
    KnowledgeChunk(
        id="mcp-incident-triage",
        domain="mcp",
        title="Grafana MCP Playbook: Multi-signal incident root-cause triage",
        content=(
            "For incident investigations, correlate all three signals before concluding:\n"
            "1. Metrics (Prometheus): identify which service, endpoint, or pod regressed, when it started, and magnitude "
            "(error rate, p95/p99 latency, CPU/memory/restarts, saturation).\n"
            "2. Logs (Loki): query error logs for the affected service around the spike window to extract exception types, "
            "downstream failures, OOMKilled, timeouts, or pool exhaustion messages.\n"
            "3. Traces (Tempo): call `search_traces` with `{ resource.service.name=\"...\" && status=error }` or high duration, "
            "then call `get_trace` on a failing trace ID to pinpoint the exact failing span and dependency.\n"
            "4. Report: concise RCA naming root-cause component, evidence from each signal, onset time, impact, and remediation."
        ),
        keywords=("mcp", "incident", "triage", "rca", "root cause", "metrics", "logs", "traces", "correlate", "oom", "latency"),
    ),
    KnowledgeChunk(
        id="mcp-rca-stop-rule",
        domain="mcp",
        title="Grafana MCP Playbook: Incident RCA stop-and-summarize rule",
        content=(
            "Stop-and-summarize rule for incident investigations:\n"
            "Once metrics, logs, and traces confirm the root cause, STOP calling additional tools and immediately emit "
            "a concise, grounded final answer. Do not re-query already confirmed series or chase unrelated healthy services. "
            "Include exact measured values, affected service/pod names, key error log message, failing trace ID, onset time, "
            "and concrete remediation in one tight summary."
        ),
        keywords=("mcp", "incident", "rca", "root cause", "stop", "summarize", "final answer", "concise", "trace id", "pod", "oom", "latency", "triage"),
    ),
    KnowledgeChunk(
        id="mcp-dashboard-update",
        domain="mcp",
        title="Grafana MCP Playbook: Safe dashboard authoring and patching",
        content=(
            "When fixing or extending an existing dashboard:\n"
            "1. Call `get_dashboard_by_uid` and inspect every panel's `expr`, `datasource`, `gridPos`, `fieldConfig.defaults.unit`, and `thresholds`.\n"
            "2. Verify every datasource UID via `list_datasources` and every metric via `list_prometheus_metric_names`.\n"
            "3. Fix only the broken panels while preserving valid panels and keeping the same `uid`.\n"
            "4. Ensure no `gridPos` overlaps (`x+w<=24`) and unique panel `id`s.\n"
            "5. Call `update_dashboard` with the full updated dashboard object (and `overwrite: true` if updating), then summarize exact changes."
        ),
        keywords=("mcp", "dashboard", "update_dashboard", "get_dashboard_by_uid", "patch", "fix", "overwrite"),
    ),
    # --- Error Recovery Playbooks ---
    KnowledgeChunk(
        id="recovery-promql-parse",
        domain="error_recovery",
        title="Error Recovery: PromQL parse or syntax error",
        content=(
            "When `query_prometheus` returns a parse/syntax error:\n"
            "1. Read the exact character/token mentioned in the error message.\n"
            "2. Check common fixes: balance parens/braces, quote label values (`{env=\"prod\"}`), "
            "use `=~` for regex, wrap range vectors `[5m]` in `rate()`/`increase()`/`avg_over_time()`, "
            "keep `le` in `sum by (le, ...)` inside `histogram_quantile()`.\n"
            "3. Verify metric name exists with `list_prometheus_metric_names` and retry the corrected query."
        ),
        keywords=("error", "recovery", "promql", "parse error", "syntax", "unexpected", "invalid"),
        is_recovery=True,
        error_patterns=("parse error", "bad_data", "invalid parameter", "unexpected", "unknown function", "expected type instant vector", "promql"),
    ),
    KnowledgeChunk(
        id="recovery-metric-not-found",
        domain="error_recovery",
        title="Error Recovery: Missing metric or empty Prometheus result",
        content=(
            "When `query_prometheus` returns empty `result: []` or 'metric not found':\n"
            "1. Do NOT guess another metric name blindly.\n"
            "2. Call `list_prometheus_metric_names` to inspect exact available metric names (check `_total`, `_seconds_bucket`, `_bytes` suffixes).\n"
            "3. Call `list_prometheus_label_values` for `service`, `job`, `namespace`, or `instance` to verify label spelling and case.\n"
            "4. Check whether a wider time window or removing overly restrictive label matchers returns series, then retry."
        ),
        keywords=("error", "recovery", "empty", "not found", "no data", "metric", "result", "label"),
        is_recovery=True,
        error_patterns=("metric not found", "no such metric", "unknown metric", "no data", "\"result\": []", "\"result\":[]", "empty result", "series not found"),
    ),
    KnowledgeChunk(
        id="recovery-logql-error",
        domain="error_recovery",
        title="Error Recovery: LogQL parse error or empty log results",
        content=(
            "When `query_loki_logs` fails or returns empty streams:\n"
            "1. Call `list_loki_label_names` to verify the exact stream label keys.\n"
            "2. Ensure a non-empty stream selector `{label=\"value\"}` with quoted string values.\n"
            "3. Move line filters (`|=`, `|~`) BEFORE parsers (`| json`, `| logfmt`), and label filters AFTER parsers.\n"
            "4. For metric LogQL queries (`count_over_time`/`rate`), ensure `[5m]` range duration is inside the function.\n"
            "5. If still empty, drop restrictive line filters or widen the time range and retry."
        ),
        keywords=("error", "recovery", "logql", "loki", "parse error", "empty", "streams"),
        is_recovery=True,
        error_patterns=("logql", "loki", "parse error", "pipeline", "empty stream", "no logs", "syntax error", "stream selector"),
    ),
    KnowledgeChunk(
        id="recovery-traceql-error",
        domain="error_recovery",
        title="Error Recovery: TraceQL error or empty trace search",
        content=(
            "When `search_traces` fails or returns no traces:\n"
            "1. Wrap the selector in `{ ... }`, leave `status=error` unquoted, and add units to duration (`duration > 500ms`).\n"
            "2. Check attribute scope: `resource.service.name` (not bare `service`), `span.http.status_code` (numeric).\n"
            "3. If empty, broaden the query first (e.g. `{ resource.service.name=\"...\" }`), inspect returned span attributes, "
            "and refine with `status=error` or `duration > ...`. Then call `get_trace` on a trace ID."
        ),
        keywords=("error", "recovery", "traceql", "tempo", "trace", "empty", "syntax"),
        is_recovery=True,
        error_patterns=("traceql", "tempo", "no traces", "\"traces\": []", "\"traces\":[]", "invalid trace", "unknown intrinsic"),
    ),
    KnowledgeChunk(
        id="recovery-dashboard-mcp",
        domain="error_recovery",
        title="Error Recovery: Dashboard update or MCP tool-argument error",
        content=(
            "When `update_dashboard` or another Grafana MCP tool returns an error:\n"
            "1. Missing/invalid datasource UID: call `list_datasources` and replace with the exact UID.\n"
            "2. Missing dashboard UID or version conflict: call `get_dashboard_by_uid`, merge your fix, keep `uid`, and pass valid JSON object.\n"
            "3. Invalid argument type (e.g. stringified JSON or missing required field): match the tool schema exactly "
            "(object for dict params, integer for limit/id, string for expr/uid) and retry once."
        ),
        keywords=("error", "recovery", "update_dashboard", "datasource", "schema", "argument", "uid", "conflict"),
        is_recovery=True,
        error_patterns=("dashboard not found", "version mismatch", "conflict", "datasource not found", "invalid argument", "missing required", "validation error", "type error"),
    ),
)
