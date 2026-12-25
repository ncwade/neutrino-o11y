"""Deterministic local observability grading package (zero external API keys)."""

from neutrino_o11y.grading.dashboard_checks import check_dashboard, find_grid_overlaps
from neutrino_o11y.grading.logql_traceql_checks import (
    check_logql_query,
    check_traceql_query,
    parse_logql,
    parse_traceql,
    validate_logql_syntax,
    validate_traceql_syntax,
)
from neutrino_o11y.grading.promql_checks import (
    check_promql_against_store,
    check_promql_query,
    check_promql_result,
    extract_promql_info,
    validate_promql_syntax,
)
from neutrino_o11y.grading.schema import (
    ALL_CATEGORIES,
    AttemptResult,
    CheckResult,
    EvalTask,
    HarnessReport,
    make_trajectory_record,
    read_trajectory_jsonl,
    render_markdown_summary,
    write_trajectory_jsonl,
)
from neutrino_o11y.grading.tasks.catalog import EVAL_CATALOG, get_tasks
from neutrino_o11y.grading.tasks.mock_mcp import (
    EVAL_ALERT_NAMES,
    EVAL_DASHBOARD_UIDS,
    EVAL_DATASOURCE_UIDS,
    EVAL_METRICS,
    EVAL_NAMESPACES,
    EVAL_PODS,
    EVAL_SERVICES,
    EVAL_TRACE_IDS,
    MockGrafanaMCP,
    OPENAI_TOOLS,
)

__all__ = [
    "ALL_CATEGORIES",
    "AttemptResult",
    "CheckResult",
    "EVAL_ALERT_NAMES",
    "EVAL_CATALOG",
    "EVAL_DASHBOARD_UIDS",
    "EVAL_DATASOURCE_UIDS",
    "EVAL_METRICS",
    "EVAL_NAMESPACES",
    "EVAL_PODS",
    "EVAL_SERVICES",
    "EVAL_TRACE_IDS",
    "EvalTask",
    "HarnessReport",
    "MockGrafanaMCP",
    "OPENAI_TOOLS",
    "check_dashboard",
    "check_logql_query",
    "check_promql_against_store",
    "check_promql_query",
    "check_promql_result",
    "check_traceql_query",
    "extract_promql_info",
    "find_grid_overlaps",
    "get_tasks",
    "make_trajectory_record",
    "parse_logql",
    "parse_traceql",
    "read_trajectory_jsonl",
    "render_markdown_summary",
    "run_benchmark",
    "validate_logql_syntax",
    "validate_promql_syntax",
    "validate_traceql_syntax",
    "write_trajectory_jsonl",
]


def __getattr__(name: str):
    if name == "run_benchmark":
        from neutrino_o11y.grading.harness import run_benchmark

        return run_benchmark
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
