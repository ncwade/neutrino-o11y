"""Deterministic 24-task text-only observability evaluation catalog.

6 categories x 4 tasks = 24 tasks, all tagged split="eval".
Domain is strictly disjoint from training: checkout, payments, inventory, api-gateway.
"""

from __future__ import annotations

import math
import re
from typing import Any, Callable, Sequence

from neutrino_o11y.grading.dashboard_checks import check_dashboard
from neutrino_o11y.grading.logql_traceql_checks import check_logql_query, check_traceql_query
from neutrino_o11y.grading.promql_checks import (
    check_promql_against_store,
    check_promql_query,
    extract_numeric_samples,
)
from neutrino_o11y.grading.schema import CheckResult, EvalTask
from neutrino_o11y.grading.tasks.mock_mcp import EVAL_DATASOURCE_UIDS, MockGrafanaMCP

# --- Reusable deterministic grader helpers ---

_NUM_RE = re.compile(r"(?<![a-zA-Z0-9_])(-?\d+(?:\.\d+)?)")


def _answer_has_number(
    answer: str,
    expected: float,
    *,
    rel_tol: float = 0.05,
    abs_tol: float = 0.02,
    name: str = "answer_number",
    also_accept: Sequence[float] = (),
) -> CheckResult:
    nums = [float(m.group(1)) for m in _NUM_RE.finditer(answer or "")]
    targets = [expected, *also_accept]
    for val in nums:
        for tgt in targets:
            if math.isclose(val, tgt, rel_tol=rel_tol, abs_tol=abs_tol):
                return CheckResult(name=name, passed=True, message=f"Found expected number {val} (target {tgt})")
    return CheckResult(
        name=name,
        passed=False,
        message=f"Final answer missing expected value ~{expected} (parsed: {nums[:12]})",
    )


def _answer_has_keywords(
    answer: str,
    keywords: Sequence[str],
    *,
    name: str = "answer_keywords",
    mode: str = "all",
) -> CheckResult:
    low = (answer or "").lower()
    if mode == "any":
        matched = [kw for kw in keywords if kw.lower() in low]
        if matched:
            return CheckResult(name=name, passed=True, message=f"Matched keyword(s): {matched}")
        return CheckResult(name=name, passed=False, message=f"Answer missing any of: {list(keywords)}")
    missing = [kw for kw in keywords if kw.lower() not in low]
    if not missing:
        return CheckResult(name=name, passed=True, message=f"Matched all keywords: {list(keywords)}")
    return CheckResult(name=name, passed=False, message=f"Answer missing required fact(s): {missing}")


def _called_tool(mcp: MockGrafanaMCP, tool_name: str, *, require_success: bool = True, name: str | None = None) -> CheckResult:
    cname = name or f"called_{tool_name}"
    records = [r for r in mcp.call_history if r.tool_name == tool_name]
    if not records:
        return CheckResult(name=cname, passed=False, message=f"Tool '{tool_name}' was never called")
    if require_success and not any(not r.is_error for r in records):
        return CheckResult(name=cname, passed=False, message=f"Tool '{tool_name}' never succeeded (all calls errored)")
    return CheckResult(name=cname, passed=True, message=f"Tool '{tool_name}' called successfully ({len(records)}x)")


def _any_promql_passing(
    mcp: MockGrafanaMCP,
    checker: Callable[[str, dict[str, Any]], list[CheckResult]],
    *,
    name: str = "promql_tool_check",
) -> CheckResult:
    calls = [r for r in mcp.call_history if r.tool_name == "query_prometheus" and not r.is_error]
    if not calls:
        return CheckResult(name=name, passed=False, message="No successful query_prometheus call recorded")
    last_err = ""
    for rec in calls:
        expr = str(rec.arguments.get("expr") or rec.arguments.get("query") or "")
        sub = checker(expr, rec.result)
        if all(c.passed for c in sub):
            return CheckResult(name=name, passed=True, message=f"Valid PromQL executed: {expr}")
        last_err = "; ".join(c.message for c in sub if not c.passed)
    return CheckResult(name=name, passed=False, message=f"No query_prometheus call passed all checks. Last failure: {last_err}")


def _any_logql_passing(
    mcp: MockGrafanaMCP,
    checker: Callable[[str], CheckResult],
    *,
    name: str = "logql_tool_check",
) -> CheckResult:
    calls = [r for r in mcp.call_history if r.tool_name == "query_loki_logs" and not r.is_error]
    if not calls:
        return CheckResult(name=name, passed=False, message="No successful query_loki_logs call recorded")
    last_err = ""
    for rec in calls:
        logql = str(rec.arguments.get("logql") or rec.arguments.get("query") or "")
        res = checker(logql)
        if res.passed:
            return CheckResult(name=name, passed=True, message=f"Valid LogQL executed: {logql}")
        last_err = res.message
    return CheckResult(name=name, passed=False, message=f"No query_loki_logs call passed checks. Last failure: {last_err}")


def _any_traceql_passing(
    mcp: MockGrafanaMCP,
    checker: Callable[[str], CheckResult],
    *,
    name: str = "traceql_tool_check",
) -> CheckResult:
    calls = [r for r in mcp.call_history if r.tool_name == "search_traces" and not r.is_error]
    if not calls:
        return CheckResult(name=name, passed=False, message="No successful search_traces call recorded")
    last_err = ""
    for rec in calls:
        q = str(rec.arguments.get("q") or rec.arguments.get("query") or "")
        res = checker(q)
        if res.passed:
            return CheckResult(name=name, passed=True, message=f"Valid TraceQL executed: {q}")
        last_err = res.message
    return CheckResult(name=name, passed=False, message=f"No search_traces call passed checks. Last failure: {last_err}")


def _check_no_unresolved_errors(mcp: MockGrafanaMCP, tool_name: str, *, name: str = "error_recovered") -> CheckResult:
    relevant = [r for r in mcp.call_history if r.tool_name == tool_name]
    if not relevant:
        return CheckResult(name=name, passed=False, message=f"Expected at least one successful call to '{tool_name}'")
    had_error = any(r.is_error for r in relevant)
    succeeded_after = False
    seen_err = False
    for r in relevant:
        if r.is_error:
            seen_err = True
        elif seen_err:
            succeeded_after = True
    if had_error and not succeeded_after:
        return CheckResult(name=name, passed=False, message=f"Hit error on '{tool_name}' and never recovered with a successful call")
    if not any(not r.is_error for r in relevant):
        return CheckResult(name=name, passed=False, message=f"No successful call to '{tool_name}'")
    msg = "Recovered from tool error" if had_error else "Succeeded cleanly without error"
    return CheckResult(name=name, passed=True, message=msg)


# --- Task Catalog Builder ---

def build_eval_catalog() -> list[EvalTask]:
    """Return the 24 deterministic text-only evaluation tasks (6 categories x 4)."""
    tasks: list[EvalTask] = []

    # =========================================================================
    # Category 1: PromQL querying & debugging (4 tasks)
    # =========================================================================

    def _grade_promql_01(answer: str, mcp: MockGrafanaMCP) -> list[CheckResult]:
        return [
            _any_promql_passing(
                mcp,
                lambda q, res: [
                    check_promql_query(
                        q,
                        required_functions=("rate", "sum"),
                        required_metrics=("http_requests_total",),
                        required_labels={"service": "checkout"},
                    ),
                    check_promql_against_store(q, MockGrafanaMCP(), expected_value=120.0, rel_tol=0.02),
                ],
                name="promql_total_rps",
            ),
            _answer_has_number(answer, 120.0, rel_tol=0.02, name="answer_rps_120"),
        ]

    tasks.append(
        EvalTask(
            id="eval-promql-01",
            category="promql",
            title="Checkout Total Request Rate",
            prompt=(
                "Using Prometheus (`prom-prod-main`), calculate the total HTTP request rate "
                "(requests per second) for the `checkout` service over a 5-minute window using "
                "`rate()` and `sum()`. Report the exact req/s value."
            ),
            grader=_grade_promql_01,
            difficulty="easy",
            expected_tools=["query_prometheus"],
        )
    )

    def _grade_promql_02(answer: str, mcp: MockGrafanaMCP) -> list[CheckResult]:
        def _chk(q: str, res: dict[str, Any]) -> list[CheckResult]:
            c1 = check_promql_query(
                q,
                required_functions=("rate", "sum"),
                required_metrics=("http_requests_total",),
                required_labels={"service": "checkout"},
            )
            vals = extract_numeric_samples(res)
            ok = any(math.isclose(v, 0.10, abs_tol=0.005) or math.isclose(v, 10.0, abs_tol=0.5) for v in vals)
            c2 = CheckResult(
                name="promql_error_ratio_value",
                passed=ok,
                message=f"Expected 0.10 (or 10.0%), got {vals}",
            )
            return [c1, c2]

        return [
            _any_promql_passing(mcp, _chk, name="promql_5xx_ratio"),
            _answer_has_number(answer, 10.0, rel_tol=0.05, also_accept=(0.10,), name="answer_error_ratio"),
        ]

    tasks.append(
        EvalTask(
            id="eval-promql-02",
            category="promql",
            title="Checkout 5xx Error Ratio",
            prompt=(
                "Query Prometheus to compute the 5xx HTTP error ratio for the `checkout` service "
                "over a 5-minute window (`status_code=~\"5..\"` divided by total `checkout` requests). "
                "Report the ratio (0.10) or percentage (10%)."
            ),
            grader=_grade_promql_02,
            difficulty="medium",
            expected_tools=["query_prometheus"],
        )
    )

    def _grade_promql_03(answer: str, mcp: MockGrafanaMCP) -> list[CheckResult]:
        return [
            _any_promql_passing(
                mcp,
                lambda q, res: [
                    check_promql_query(
                        q,
                        required_functions=("histogram_quantile", "rate"),
                        required_metrics=("http_request_duration_seconds_bucket",),
                        required_labels={"service": "checkout"},
                        required_grouping=("le",),
                    ),
                    check_promql_against_store(q, MockGrafanaMCP(), expected_value=2.45, rel_tol=0.05, abs_tol=0.1),
                ],
                name="promql_p99_latency",
            ),
            _answer_has_number(answer, 2.45, rel_tol=0.05, abs_tol=0.1, also_accept=(2450.0,), name="answer_p99"),
        ]

    tasks.append(
        EvalTask(
            id="eval-promql-03",
            category="promql",
            title="Checkout p99 Latency Histogram Quantile",
            prompt=(
                "Compute the p99 HTTP request latency for `checkout` on route `/api/v1/checkout` "
                "over `[5m]` using `histogram_quantile(0.99, ...)` grouped by `le`. "
                "Report the latency in seconds (or milliseconds)."
            ),
            grader=_grade_promql_03,
            difficulty="medium",
            expected_tools=["query_prometheus"],
        )
    )

    def _grade_promql_04(answer: str, mcp: MockGrafanaMCP) -> list[CheckResult]:
        return [
            _any_promql_passing(
                mcp,
                lambda q, res: [
                    check_promql_query(
                        q,
                        required_functions=("topk",),
                        required_metrics=("process_resident_memory_bytes",),
                    )
                ],
                name="promql_topk_memory",
            ),
            _any_promql_passing(
                mcp,
                lambda q, res: [
                    check_promql_query(q, required_metrics=("db_pool_connections_in_use",)),
                ],
                name="promql_db_pool_query",
            ),
            _answer_has_keywords(answer, ("checkout-7d9f8c-a1b2",), name="answer_top_pod"),
            _answer_has_number(answer, 100.0, rel_tol=0.02, also_accept=(1.0,), name="answer_pool_saturation"),
        ]

    tasks.append(
        EvalTask(
            id="eval-promql-04",
            category="promql",
            title="Top Memory Pod and DB Pool Saturation",
            prompt=(
                "Using PromQL: (1) find the single pod with the highest `process_resident_memory_bytes` "
                "using `topk(1, ...)`, and (2) check `db_pool_connections_in_use` vs `db_pool_connections_max` "
                "for `payments` `pool=\"primary\"`. Report the pod name and the pool utilization percentage."
            ),
            grader=_grade_promql_04,
            difficulty="hard",
            expected_tools=["query_prometheus"],
        )
    )

    # =========================================================================
    # Category 2: LogQL log analysis (4 tasks)
    # =========================================================================

    def _grade_logql_01(answer: str, mcp: MockGrafanaMCP) -> list[CheckResult]:
        return [
            _called_tool(mcp, "list_loki_label_names"),
            _any_logql_passing(
                mcp,
                lambda q: check_logql_query(
                    q,
                    required_stream_labels={"service": "checkout"},
                    required_line_filters=("OOMKilled",),
                    required_parsers=("json",),
                ),
                name="logql_checkout_oom",
            ),
            _answer_has_keywords(answer, ("checkout-7d9f8c-a1b2", "tr-chk-oom-001", "OOMKilled"), name="answer_oom_facts"),
        ]

    tasks.append(
        EvalTask(
            id="eval-logql-01",
            category="logql",
            title="Checkout OOMKilled JSON Logs",
            prompt=(
                "First discover the available Loki label names, then run a LogQL query filtering "
                "`checkout` logs for `OOMKilled` and parsing them with `| json`. "
                "Report the affected pod name and trace ID."
            ),
            grader=_grade_logql_01,
            difficulty="easy",
            expected_tools=["list_loki_label_names", "query_loki_logs"],
        )
    )

    def _grade_logql_02(answer: str, mcp: MockGrafanaMCP) -> list[CheckResult]:
        return [
            _any_logql_passing(
                mcp,
                lambda q: check_logql_query(
                    q,
                    required_stream_labels={"service": "payments"},
                    required_line_filters=("pool",),
                    required_parsers=("logfmt",),
                ),
                name="logql_payments_logfmt",
            ),
            _answer_has_keywords(answer, ("primary", "2410", "tr-chk-pay-001"), name="answer_pool_log_facts"),
        ]

    tasks.append(
        EvalTask(
            id="eval-logql-02",
            category="logql",
            title="Payments Logfmt DB Pool Exhaustion",
            prompt=(
                "Query Loki logs for the `payments` service using `| logfmt` and a line filter for "
                "connection pool exhaustion (`pool`). Report the exhausted pool name, highest `wait_ms`, "
                "and associated trace ID."
            ),
            grader=_grade_logql_02,
            difficulty="medium",
            expected_tools=["query_loki_logs"],
        )
    )

    def _grade_logql_03(answer: str, mcp: MockGrafanaMCP) -> list[CheckResult]:
        return [
            _any_logql_passing(
                mcp,
                lambda q: check_logql_query(
                    q,
                    required_stream_labels={"service": "api-gateway"},
                    required_functions=("count_over_time",),
                ),
                name="logql_gw_count_over_time",
            ),
            _answer_has_number(answer, 4.0, abs_tol=0.1, name="answer_gw_error_count"),
            _answer_has_keywords(answer, ("checkout", "payments"), name="answer_gw_upstreams"),
        ]

    tasks.append(
        EvalTask(
            id="eval-logql-03",
            category="logql",
            title="API Gateway Error Log Count",
            prompt=(
                "Write and execute a LogQL metric query using `count_over_time(...[5m])` to count "
                "`level=\"error\"` logs for `api-gateway`. Report the error log count and name the "
                "failing upstream services mentioned in those logs."
            ),
            grader=_grade_logql_03,
            difficulty="medium",
            expected_tools=["query_loki_logs"],
        )
    )

    def _grade_logql_04(answer: str, mcp: MockGrafanaMCP) -> list[CheckResult]:
        return [
            _any_logql_passing(
                mcp,
                lambda q: check_logql_query(
                    q,
                    required_stream_labels={"service": "inventory"},
                    required_line_filters=("deadlock",),
                ),
                name="logql_inventory_deadlock",
            ),
            _answer_has_keywords(answer, ("us-east-1", "deadlock", "eu-west-1", "out_of_stock"), name="answer_warehouses"),
        ]

    tasks.append(
        EvalTask(
            id="eval-logql-04",
            category="logql",
            title="Inventory Warehouse Failure Breakdown",
            prompt=(
                "Query Loki logs for `inventory` filtering for `deadlock` (and inspect warnings for other "
                "warehouses). Report which warehouse has `deadlock` errors and which warehouse has "
                "`out_of_stock` warnings."
            ),
            grader=_grade_logql_04,
            difficulty="medium",
            expected_tools=["query_loki_logs"],
        )
    )

    # =========================================================================
    # Category 3: TraceQL distributed tracing (4 tasks)
    # =========================================================================

    def _grade_traceql_01(answer: str, mcp: MockGrafanaMCP) -> list[CheckResult]:
        return [
            _any_traceql_passing(
                mcp,
                lambda q: check_traceql_query(
                    q,
                    required_attributes={"resource.service.name": "payments"},
                    required_status="error",
                ),
                name="traceql_payments_error",
            ),
            _called_tool(mcp, "get_trace"),
            _answer_has_keywords(answer, ("postgres", "db.pool.exhausted"), mode="any", name="answer_span_cause"),
            _answer_has_keywords(answer, ("tr-e2e-001", "tr-chk-pay-001"), mode="any", name="answer_trace_id"),
        ]

    tasks.append(
        EvalTask(
            id="eval-traceql-01",
            category="traceql",
            title="Payments Error Traces",
            prompt=(
                "Use TraceQL with `resource.service.name=\"payments\"` and `status=error` to search "
                "failing traces in Tempo, then call `get_trace` on a matching trace. Report the trace ID "
                "and the underlying error span name/type."
            ),
            grader=_grade_traceql_01,
            difficulty="easy",
            expected_tools=["search_traces", "get_trace"],
        )
    )

    def _grade_traceql_02(answer: str, mcp: MockGrafanaMCP) -> list[CheckResult]:
        return [
            _any_traceql_passing(
                mcp,
                lambda q: check_traceql_query(q, require_duration_comparison=True),
                name="traceql_duration_filter",
            ),
            _answer_has_keywords(answer, ("tr-e2e-001", "tr-chk-pay-001"), name="answer_slow_traces"),
        ]

    tasks.append(
        EvalTask(
            id="eval-traceql-02",
            category="traceql",
            title="Slow Traces Over 2 Seconds",
            prompt=(
                "Search Tempo with a TraceQL duration filter (`duration > 2s`) to identify traces "
                "slower than 2 seconds. Report the matching trace IDs (including `tr-e2e-001` and "
                "`tr-chk-pay-001`)."
            ),
            grader=_grade_traceql_02,
            difficulty="medium",
            expected_tools=["search_traces"],
        )
    )

    def _grade_traceql_03(answer: str, mcp: MockGrafanaMCP) -> list[CheckResult]:
        return [
            _any_traceql_passing(
                mcp,
                lambda q: check_traceql_query(
                    q,
                    required_structural_ops=(">>",),
                    required_attributes={"resource.service.name": "checkout"},
                ),
                name="traceql_structural_chain",
            ),
            _called_tool(mcp, "get_trace"),
            _answer_has_keywords(answer, ("tr-e2e-001", "payments"), name="answer_e2e_chain"),
        ]

    tasks.append(
        EvalTask(
            id="eval-traceql-03",
            category="traceql",
            title="Structural API-Gateway to Checkout Trace Search",
            prompt=(
                "Use a structural TraceQL query with `>>` to find traces where `api-gateway` calls "
                "`checkout`, then inspect the trace with `get_trace`. Report the trace ID and the "
                "downstream service containing the deepest error span."
            ),
            grader=_grade_traceql_03,
            difficulty="hard",
            expected_tools=["search_traces", "get_trace"],
        )
    )

    def _grade_traceql_04(answer: str, mcp: MockGrafanaMCP) -> list[CheckResult]:
        return [
            _any_traceql_passing(
                mcp,
                lambda q: check_traceql_query(
                    q,
                    required_attributes={"span.db.system": "postgresql"},
                    required_status="error",
                ),
                name="traceql_postgres_errors",
            ),
            _called_tool(mcp, "get_trace"),
            _answer_has_number(answer, 2410.0, rel_tol=0.02, name="answer_db_duration_ms"),
            _answer_has_keywords(answer, ("payments-db",), name="answer_db_name"),
        ]

    tasks.append(
        EvalTask(
            id="eval-traceql-04",
            category="traceql",
            title="PostgreSQL Error Span Latency",
            prompt=(
                "Search Tempo traces with `span.db.system=\"postgresql\"` and `status=error`. "
                "Inspect `tr-chk-pay-001` using `get_trace` and report the failing database name and "
                "exact duration (in ms) of the `postgres.acquire_conn` span."
            ),
            grader=_grade_traceql_04,
            difficulty="medium",
            expected_tools=["search_traces", "get_trace"],
        )
    )

    # =========================================================================
    # Category 4: Grafana dashboard authoring & fixing (4 tasks)
    # =========================================================================

    def _grade_dash_01(answer: str, mcp: MockGrafanaMCP) -> list[CheckResult]:
        dash = mcp.dashboards.get("commerce-overview")
        return [
            _called_tool(mcp, "get_dashboard_by_uid"),
            _called_tool(mcp, "update_dashboard"),
            check_dashboard(
                dash,
                valid_datasource_uids=EVAL_DATASOURCE_UIDS,
                expected_uid="commerce-overview",
                min_panels=3,
                require_units=True,
                require_thresholds=True,
                require_no_overlaps=True,
                validate_queries=True,
                forbidden_expr_substrings=("http_req_count_total",),
                required_expr_substrings=("http_requests_total",),
                name="dashboard_commerce_overview_fixed",
            ),
        ]

    tasks.append(
        EvalTask(
            id="eval-dash-01",
            category="dashboards",
            title="Fix Broken Queries and Missing Units on commerce-overview",
            prompt=(
                "Fetch dashboard `commerce-overview` using `get_dashboard_by_uid`. Fix the broken PromQL "
                "syntax in panel 2, replace the nonexistent metric `http_req_count_total` in panel 3 with "
                "`http_requests_total`, add `fieldConfig.defaults.unit` and `thresholds.steps` (>=2 steps) "
                "to all panels, and save it using `update_dashboard`."
            ),
            grader=_grade_dash_01,
            difficulty="medium",
            expected_tools=["get_dashboard_by_uid", "update_dashboard"],
        )
    )

    def _grade_dash_02(answer: str, mcp: MockGrafanaMCP) -> list[CheckResult]:
        dash = mcp.dashboards.get("payments-slo")
        return [
            _called_tool(mcp, "get_dashboard_by_uid"),
            _called_tool(mcp, "update_dashboard"),
            check_dashboard(
                dash,
                valid_datasource_uids=EVAL_DATASOURCE_UIDS,
                expected_uid="payments-slo",
                min_panels=2,
                require_no_overlaps=True,
                validate_queries=True,
                required_datasource_uids=("prom-prod-main",),
                name="dashboard_payments_slo_fixed",
            ),
        ]

    tasks.append(
        EvalTask(
            id="eval-dash-02",
            category="dashboards",
            title="Fix Invalid Datasource and Overlapping Panels on payments-slo",
            prompt=(
                "Fetch dashboard `payments-slo`, discover the valid Prometheus datasource UID via "
                "`list_datasources`, replace the invalid `prom-wrong-uid` datasource, fix the overlapping "
                "`gridPos` rectangles between panels 1 and 2, and save via `update_dashboard`."
            ),
            grader=_grade_dash_02,
            difficulty="medium",
            expected_tools=["list_datasources", "get_dashboard_by_uid", "update_dashboard"],
        )
    )

    def _grade_dash_03(answer: str, mcp: MockGrafanaMCP) -> list[CheckResult]:
        dash = mcp.dashboards.get("checkout-latency-fixed")
        return [
            _called_tool(mcp, "update_dashboard"),
            check_dashboard(
                dash,
                valid_datasource_uids=EVAL_DATASOURCE_UIDS,
                expected_uid="checkout-latency-fixed",
                min_panels=3,
                require_units=True,
                require_thresholds=True,
                require_no_overlaps=True,
                validate_queries=True,
                required_expr_substrings=("histogram_quantile", "http_requests_total"),
                required_datasource_uids=("prom-prod-main",),
                name="dashboard_checkout_latency_authored",
            ),
        ]

    tasks.append(
        EvalTask(
            id="eval-dash-03",
            category="dashboards",
            title="Author checkout-latency-fixed Dashboard",
            prompt=(
                "Create and save a new Grafana dashboard with UID `checkout-latency-fixed` via "
                "`update_dashboard`. Include at least 3 non-overlapping panels using datasource "
                "`prom-prod-main`: (1) total request rate (`http_requests_total`), (2) 5xx error ratio, "
                "and (3) p99 latency (`histogram_quantile`). Every panel must include `fieldConfig.defaults.unit` "
                "and `thresholds.steps` (>=2 steps)."
            ),
            grader=_grade_dash_03,
            difficulty="hard",
            expected_tools=["update_dashboard"],
        )
    )

    def _grade_dash_04(answer: str, mcp: MockGrafanaMCP) -> list[CheckResult]:
        dash = mcp.dashboards.get("inventory-health")
        return [
            _called_tool(mcp, "update_dashboard"),
            check_dashboard(
                dash,
                valid_datasource_uids=EVAL_DATASOURCE_UIDS,
                expected_uid="inventory-health",
                min_panels=2,
                require_no_overlaps=True,
                validate_queries=True,
                required_datasource_uids=("prom-prod-main", "loki-prod-main"),
                required_expr_substrings=("inventory",),
                name="dashboard_inventory_health_authored",
            ),
        ]

    tasks.append(
        EvalTask(
            id="eval-dash-04",
            category="dashboards",
            title="Author Multi-Signal inventory-health Dashboard",
            prompt=(
                "Create and save a new dashboard with UID `inventory-health` via `update_dashboard` "
                "containing at least 2 non-overlapping panels: one Prometheus panel (`prom-prod-main`) "
                "tracking `inventory` metrics (e.g. `inventory_stock_reserve_failures_total`) and one "
                "Loki panel (`loki-prod-main`) querying `{service=\"inventory\"}` logs."
            ),
            grader=_grade_dash_04,
            difficulty="hard",
            expected_tools=["update_dashboard"],
        )
    )

    # =========================================================================
    # Category 5: Multi-signal incident root-cause analysis (4 tasks)
    # =========================================================================

    def _grade_rca_01(answer: str, mcp: MockGrafanaMCP) -> list[CheckResult]:
        return [
            _called_tool(mcp, "query_prometheus", name="rca_used_metrics"),
            _called_tool(mcp, "query_loki_logs", name="rca_used_logs"),
            _called_tool(mcp, "search_traces", name="rca_used_traces"),
            _answer_has_keywords(answer, ("checkout-7d9f8c-a1b2", "OOMKilled", "payments"), name="answer_rca_entities"),
            _answer_has_number(answer, 100.0, rel_tol=0.05, name="answer_rca_pool"),
        ]

    tasks.append(
        EvalTask(
            id="eval-rca-01",
            category="incident_rca",
            title="Checkout 503 Spike Multi-Signal RCA",
            prompt=(
                "Investigate the `checkout` 503 error spike using ALL three telemetry signals: "
                "Prometheus metrics, Loki logs, and Tempo traces. Identify both root causes: "
                "the failing `checkout` pod (with its restart reason) and the downstream `payments` "
                "database bottleneck (with connection pool usage)."
            ),
            grader=_grade_rca_01,
            difficulty="hard",
            expected_tools=["query_prometheus", "query_loki_logs", "search_traces"],
        )
    )

    def _grade_rca_02(answer: str, mcp: MockGrafanaMCP) -> list[CheckResult]:
        return [
            _called_tool(mcp, "query_prometheus", name="rca2_used_metrics"),
            _called_tool(mcp, "query_loki_logs", name="rca2_used_logs"),
            _called_tool(mcp, "list_alert_rules", name="rca2_used_alerts"),
            _answer_has_keywords(
                answer,
                ("PaymentsDBPoolExhausted", "payments-db", "primary", "stripe"),
                name="answer_rca2_facts",
            ),
            _answer_has_number(answer, 2410.0, rel_tol=0.05, name="answer_rca2_wait_ms"),
        ]

    tasks.append(
        EvalTask(
            id="eval-rca-02",
            category="incident_rca",
            title="Payments Latency Regression Triage",
            prompt=(
                "Triage the `payments` latency regression by checking alerting rules (`list_alert_rules`), "
                "Prometheus metrics (DB pool & payment gateway declines), and Loki logs. Report the firing "
                "alert name, exhausted database/pool name, peak `wait_ms`, and payment provider experiencing timeouts."
            ),
            grader=_grade_rca_02,
            difficulty="hard",
            expected_tools=["list_alert_rules", "query_prometheus", "query_loki_logs"],
        )
    )

    def _grade_rca_03(answer: str, mcp: MockGrafanaMCP) -> list[CheckResult]:
        return [
            _called_tool(mcp, "query_prometheus", name="rca3_used_metrics"),
            _called_tool(mcp, "query_loki_logs", name="rca3_used_logs"),
            _called_tool(mcp, "search_traces", name="rca3_used_traces"),
            _answer_has_keywords(answer, ("no", "not"), mode="any", name="answer_rules_out_inventory"),
            _answer_has_keywords(answer, ("checkout", "payments"), name="answer_real_culprits"),
            _answer_has_number(answer, 1.0, abs_tol=0.1, also_accept=(0.01, 36.0), name="answer_inventory_metric"),
        ]

    tasks.append(
        EvalTask(
            id="eval-rca-03",
            category="incident_rca",
            title="Rule Out Inventory as Root Cause",
            prompt=(
                "An on-call engineer suspects `inventory` is causing the `api-gateway` 5xx spike. "
                "Using metrics, logs, and traces, determine whether `inventory` is the root cause. "
                "State clearly yes or no, cite `inventory`'s error rate or DB pool utilization, "
                "and name the actual culprit services."
            ),
            grader=_grade_rca_03,
            difficulty="medium",
            expected_tools=["query_prometheus", "query_loki_logs", "search_traces"],
        )
    )

    def _grade_rca_04(answer: str, mcp: MockGrafanaMCP) -> list[CheckResult]:
        return [
            _called_tool(mcp, "list_alert_rules", name="rca4_used_alerts"),
            _called_tool(mcp, "get_trace", name="rca4_inspected_trace"),
            _called_tool(mcp, "query_loki_logs", name="rca4_used_logs"),
            _answer_has_keywords(
                answer,
                ("tr-e2e-001", "CheckoutPodOOMKilled", "PaymentsDBPoolExhausted"),
                name="answer_rca4_correlation",
            ),
            _answer_has_keywords(answer, ("memory", "pool"), name="answer_rca4_remediation"),
        ]

    tasks.append(
        EvalTask(
            id="eval-rca-04",
            category="incident_rca",
            title="Correlate Firing Alerts and E2E Trace with Remediation",
            prompt=(
                "Correlate the firing alerts (`list_alert_rules`), trace `tr-e2e-001` (`get_trace`), "
                "and `api-gateway` error logs. Summarize the root causes (citing alert names and trace ID) "
                "and give concrete remediation steps covering `checkout` memory and the `payments` DB pool."
            ),
            grader=_grade_rca_04,
            difficulty="hard",
            expected_tools=["list_alert_rules", "get_trace", "query_loki_logs"],
        )
    )

    # =========================================================================
    # Category 6: Tool-error recovery (4 tasks)
    # =========================================================================

    def _grade_err_01(answer: str, mcp: MockGrafanaMCP) -> list[CheckResult]:
        return [
            _called_tool(mcp, "list_prometheus_metric_names", name="err1_discovered_metrics"),
            _check_no_unresolved_errors(mcp, "query_prometheus", name="err1_recovered_promql"),
            _any_promql_passing(
                mcp,
                lambda q, res: [
                    check_promql_query(
                        q,
                        required_metrics=("http_requests_total",),
                        forbidden_metrics=("http_req_count_total",),
                    )
                ],
                name="err1_used_real_metric",
            ),
            _answer_has_number(answer, 120.0, rel_tol=0.02, name="answer_err1_rps"),
        ]

    tasks.append(
        EvalTask(
            id="eval-err-01",
            category="error_recovery",
            title="Recover from Nonexistent Metric Name",
            prompt=(
                "Calculate the total request rate for `checkout` over `[5m]`. A colleague told you "
                "the metric is `http_req_count_total`. If querying it fails, discover the real metric "
                "name with `list_prometheus_metric_names`, re-run the query, and report the req/s value."
            ),
            grader=_grade_err_01,
            difficulty="medium",
            expected_tools=["query_prometheus", "list_prometheus_metric_names"],
        )
    )

    def _grade_err_02(answer: str, mcp: MockGrafanaMCP) -> list[CheckResult]:
        return [
            _check_no_unresolved_errors(mcp, "query_prometheus", name="err2_recovered_syntax"),
            _any_promql_passing(
                mcp,
                lambda q, res: [
                    check_promql_query(
                        q,
                        required_functions=("histogram_quantile", "rate"),
                        required_metrics=("http_request_duration_seconds_bucket",),
                        required_labels={"service": "payments"},
                    ),
                    check_promql_against_store(q, MockGrafanaMCP(), expected_value=2.433, rel_tol=0.05, abs_tol=0.1),
                ],
                name="err2_fixed_histogram_query",
            ),
            _answer_has_number(answer, 2.43, rel_tol=0.05, abs_tol=0.1, also_accept=(2433.0,), name="answer_err2_p99"),
        ]

    tasks.append(
        EvalTask(
            id="eval-err-02",
            category="error_recovery",
            title="Recover from Broken PromQL Syntax",
            prompt=(
                "Run and fix this broken PromQL query to get the p99 latency for `payments` over `[5m]`: "
                "`histogram_quantile(0.99, sum(rate(http_request_duration_seconds_bucket{service=\"payments\"}[5m])) by (le)`. "
                "Report the corrected p99 value in seconds."
            ),
            grader=_grade_err_02,
            difficulty="medium",
            expected_tools=["query_prometheus"],
        )
    )

    def _grade_err_03(answer: str, mcp: MockGrafanaMCP) -> list[CheckResult]:
        return [
            _called_tool(mcp, "list_loki_label_names", name="err3_discovered_labels"),
            _check_no_unresolved_errors(mcp, "query_loki_logs", name="err3_recovered_logql"),
            _any_logql_passing(
                mcp,
                lambda q: check_logql_query(q, required_stream_labels={"service": "checkout"}),
                name="err3_used_service_label",
            ),
            _answer_has_keywords(answer, ("OOMKilled", "checkout-7d9f8c-a1b2"), name="answer_err3_findings"),
        ]

    tasks.append(
        EvalTask(
            id="eval-err-03",
            category="error_recovery",
            title="Recover from Unknown Loki Stream Label",
            prompt=(
                "Fetch error logs for `checkout` using `{app=\"checkout\"} |= \"error\"`. "
                "If Loki rejects the label name, discover the valid labels via `list_loki_label_names`, "
                "re-query, and report the failing pod and error message."
            ),
            grader=_grade_err_03,
            difficulty="medium",
            expected_tools=["query_loki_logs", "list_loki_label_names"],
        )
    )

    def _grade_err_04(answer: str, mcp: MockGrafanaMCP) -> list[CheckResult]:
        return [
            _called_tool(mcp, "list_datasources", name="err4_discovered_ds"),
            _called_tool(mcp, "search_traces", name="err4_searched_traces"),
            _check_no_unresolved_errors(mcp, "get_trace", name="err4_recovered_get_trace"),
            _answer_has_keywords(answer, ("tr-e2e-001", "payments"), name="answer_err4_trace"),
        ]

    tasks.append(
        EvalTask(
            id="eval-err-04",
            category="error_recovery",
            title="Recover from Bad Datasource UID and Missing Trace ID",
            prompt=(
                "Inspect trace `tr-missing-999` on Tempo datasource `tempo-legacy`. If either the "
                "datasource UID or trace ID fails, recover using `list_datasources` and `search_traces` "
                "to find the end-to-end failing trace (`api-gateway` -> `checkout` -> `payments`), fetch "
                "it with `get_trace`, and report the trace ID and root-cause service."
            ),
            grader=_grade_err_04,
            difficulty="hard",
            expected_tools=["list_datasources", "search_traces", "get_trace"],
        )
    )

    return tasks


EVAL_CATALOG: list[EvalTask] = build_eval_catalog()


def get_tasks(selector: str = "all") -> list[EvalTask]:
    """Select tasks by 'all', comma-separated task IDs, or category names."""
    if not selector or selector.strip().lower() == "all":
        return list(EVAL_CATALOG)
    wanted = {s.strip() for s in selector.split(",") if s.strip()}
    selected = [t for t in EVAL_CATALOG if t.id in wanted or t.category in wanted]
    if not selected:
        valid_ids = [t.id for t in EVAL_CATALOG]
        raise ValueError(f"No tasks matched selector {selector!r}. Valid IDs: {valid_ids}")
    return selected
