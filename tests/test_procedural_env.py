"""Unit tests for ProceduralO11yEnv (300 deterministic uncontaminated 5-pillar tasks)."""

from __future__ import annotations

import json
from collections import Counter

from neutrino_o11y.grading.procedural_env import (
    ALL_PROCEDURAL_CATEGORIES,
    _get_blocklist,
    assert_task_uncontaminated,
    generate_procedural_tasks,
)


def _replay_oracle(task):
    """Replay an oracle trajectory through a fresh MockSession and return (msgs, session)."""
    session = task.reset()
    oracle = task.oracle_trajectory()
    for msg in oracle:
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                fn = tc["function"]["name"]
                fa = json.loads(tc["function"]["arguments"])
                session.call_tool(fn, fa)
    return oracle, session


def test_generates_300_deterministic_uncontaminated_tasks():
    tasks_a = generate_procedural_tasks(seed=2026, n_per_category=60)
    tasks_b = generate_procedural_tasks(seed=2026, n_per_category=60)

    assert len(tasks_a) == 300
    counts = Counter(t.category for t in tasks_a)
    assert set(counts.keys()) == set(ALL_PROCEDURAL_CATEGORIES)
    assert len(ALL_PROCEDURAL_CATEGORIES) == 5
    for cat in ALL_PROCEDURAL_CATEGORIES:
        assert counts[cat] == 60

    # Deterministic reproducibility
    assert [t.task_id for t in tasks_a] == [t.task_id for t in tasks_b]
    assert [t.prompt for t in tasks_a] == [t.prompt for t in tasks_b]
    assert [t.metadata for t in tasks_a] == [t.metadata for t in tasks_b]

    # Explicit anti-contamination check
    local_terms, o11y_phrases = _get_blocklist()
    assert len(local_terms) >= 10
    for t in tasks_a:
        assert_task_uncontaminated(t, local_terms, o11y_phrases)


def test_oracle_scores_100_percent_all_300_tasks():
    tasks = generate_procedural_tasks(seed=2026, n_per_category=60)
    failures = []
    for task in tasks:
        msgs, sess = _replay_oracle(task)
        res = task.grade(msgs, sess)
        if not res.passed or res.score != 1.0:
            failures.append((task.task_id, task.category, res.score, res.failed_checks))
    assert not failures, f"Oracle failed {len(failures)}/300 tasks: {failures[:10]}"


def test_dashboard_extend_adversarial_clobber_and_patch():
    task = generate_procedural_tasks(seed=7, n_per_category=2)[0]
    assert task.category == "dashboard_extend"
    uid = task.metadata["uid"]

    sess_bad = task.reset()
    raw = json.loads(sess_bad.call_tool("get_dashboard_by_uid", {"uid": uid}))["dashboard"]
    bad_dash = {
        "uid": uid,
        "title": raw["title"],
        "panels": [{"id": 99, "title": task.metadata["new_panel"], "type": "timeseries", "datasource": {"uid": "prom-telemetry"}, "gridPos": {"x": 0, "y": 0, "w": 12, "h": 8}, "targets": [{"expr": "up"}]}],
    }
    sess_bad.call_tool("update_dashboard", {"dashboard": bad_dash})
    res_bad = task.grade([{"role": "user", "content": task.prompt}, {"role": "assistant", "content": f"Updated {uid}"}], sess_bad)
    assert not res_bad.passed
    assert any(c.startswith("seeded_panel_deleted:") for c in res_bad.failed_checks)

    sess_patch = task.reset()
    dash0 = json.loads(sess_patch.call_tool("get_dashboard_by_uid", {"uid": uid}))["dashboard"]
    orig_count = len(dash0["panels"])
    next_y = max(p["gridPos"]["y"] + p["gridPos"]["h"] for p in dash0["panels"])
    patched = json.loads(sess_patch.call_tool("patch_dashboard", {
        "uid": uid,
        "newPanels": [{
            "id": 99,
            "title": "Extra Check",
            "type": "stat",
            "datasource": {"type": "prometheus", "uid": "prom-telemetry"},
            "gridPos": {"x": 0, "y": next_y, "w": 12, "h": 8},
            "targets": [{"refId": "A", "expr": "queue_depth_items"}],
        }],
    }))
    assert patched["panelCount"] == orig_count + 1


def test_logql_aggregate_adversarial_truncation_and_parser_order():
    tasks = generate_procedural_tasks(seed=2026, n_per_category=5)
    logql_tasks = [t for t in tasks if t.category == "logql_aggregate"]
    assert {t.metadata["mode"] for t in logql_tasks} == {"count", "max", "sum_by", "regex_exclude", "parser_filter"}

    for t in logql_tasks:
        sess = t.reset()
        raw_res = json.loads(sess.call_tool("query_loki_logs", {"logql": f'{{service="{t.metadata["service"]}"}}', "limit": 50}))
        assert raw_res["truncated"] is True
        assert raw_res["returned_lines"] == 50
        msgs = [
            {"role": "user", "content": t.prompt},
            {"role": "assistant", "content": "I counted 50 matching lines in the raw logs."},
        ]
        res = t.grade(msgs, sess)
        assert not res.passed
        assert "missing_logql_metric_aggregation" in res.failed_checks

    # Explicitly test parser-before-numeric-filter error on parser_filter task
    pf_task = next(t for t in logql_tasks if t.metadata["mode"] == "parser_filter")
    sess_pf = pf_task.reset()
    bad_q = f'sum(count_over_time({{service="{pf_task.metadata["service"]}"}} | lag_ms > 500 | duration_ms > 500 | wait_ms > 500 | depth_items > 500 | retries > 500 [1h]))'
    err = json.loads(sess_pf.call_tool("query_loki_logs", {"logql": bad_q}))
    assert err.get("isError") is True
    assert "AFTER" in err["error"]


def test_tempo_trace_ms_adversarial_truncation_and_unit_errors_fail():
    tasks = generate_procedural_tasks(seed=2026, n_per_category=3)
    tempo_task = next(t for t in tasks if t.category == "tempo_trace_ms")
    tid = tempo_task.metadata["trace_id"]
    dur_ms = tempo_task.metadata["leaf_dur_ms"]
    leaf_svc = tempo_task.metadata["leaf_svc"]
    leaf_op = tempo_task.metadata["leaf_op"]

    sess1 = tempo_task.reset()
    sess1.call_tool("get_trace", {"traceId": tid})
    r1 = tempo_task.grade(
        [{"role": "user", "content": tempo_task.prompt}, {"role": "assistant", "content": f"Trace {tid[:12]} failed in {leaf_svc} {leaf_op} taking {dur_ms} ms."}],
        sess1,
    )
    assert not r1.passed
    assert "missing_full_32hex_trace_id" in r1.failed_checks

    sess2 = tempo_task.reset()
    sess2.call_tool("get_trace", {"traceId": tid})
    r2 = tempo_task.grade(
        [{"role": "user", "content": tempo_task.prompt}, {"role": "assistant", "content": f"Trace {tid} failed in {leaf_svc} {leaf_op} taking {int(dur_ms * 1_000_000)} ns."}],
        sess2,
    )
    assert not r2.passed
    assert any(c.startswith("wrong_child_span_ms_") for c in r2.failed_checks)

    sess3 = tempo_task.reset()
    sess3.call_tool("get_trace", {"traceId": tid})
    r3 = tempo_task.grade(
        [{"role": "user", "content": tempo_task.prompt}, {"role": "assistant", "content": f"Trace {tid} failed in {leaf_svc} {leaf_op} taking {dur_ms * 1000.0} ms."}],
        sess3,
    )
    assert not r3.passed
    assert any(c.startswith("wrong_child_span_ms_") for c in r3.failed_checks)


def test_multi_signal_rca_adversarial_wrong_service_fails():
    tasks = generate_procedural_tasks(seed=2026, n_per_category=3)
    rca_task = next(t for t in tasks if t.category == "multi_signal_rca")
    assert "prom-telemetry" in rca_task.prompt
    assert "datasource discovery is optional" in rca_task.prompt
    sess = rca_task.reset()
    false_lead = rca_task.metadata["false_lead"]
    res = rca_task.grade(
        [
            {"role": "user", "content": rca_task.prompt},
            {"role": "assistant", "content": f"I think {false_lead} is the culprit based on warning logs."},
        ],
        sess,
    )
    assert not res.passed
    assert res.score < 0.5
    assert "insufficient_signals_queried" in res.failed_checks
    assert any(c.startswith("missing_culprit_") for c in res.failed_checks)


def test_promql_query_adversarial_missing_le_and_rate_on_gauge_fail():
    tasks = generate_procedural_tasks(seed=2026, n_per_category=5)
    prom_tasks = [t for t in tasks if t.category == "promql_query"]
    assert {t.metadata["mode"] for t in prom_tasks} == {
        "histogram_p95",
        "histogram_p99_top",
        "error_ratio",
        "gauge_agg",
        "topk_burn",
    }

    # Missing `le` in histogram_quantile MUST error and fail
    hist_task = next(t for t in prom_tasks if t.metadata["mode"] == "histogram_p95")
    sess_h = hist_task.reset()
    bad_hist = f'histogram_quantile(0.95, sum(rate({hist_task.metadata["metric"]}{{service="{hist_task.metadata["service"]}"}}[5m])))'
    err_h = json.loads(sess_h.call_tool("query_prometheus", {"expr": bad_hist}))
    assert err_h.get("isError") is True
    assert "le" in err_h["error"]
    res_h = hist_task.grade([{"role": "user", "content": hist_task.prompt}, {"role": "assistant", "content": "0.5 seconds"}], sess_h)
    assert not res_h.passed
    assert "invalid_or_missing_promql_histogram_p95" in res_h.failed_checks

    # Applying rate() on a gauge metric MUST error and fail
    gauge_task = next(t for t in prom_tasks if t.metadata["mode"] == "gauge_agg")
    sess_g = gauge_task.reset()
    bad_gauge = f'rate({gauge_task.metadata["metric"]}{{service="{gauge_task.metadata["service"]}"}}[5m])'
    err_g = json.loads(sess_g.call_tool("query_prometheus", {"expr": bad_gauge}))
    assert err_g.get("isError") is True
    assert "gauge" in err_g["error"].lower()
    res_g = gauge_task.grade([{"role": "user", "content": gauge_task.prompt}, {"role": "assistant", "content": "12.0"}], sess_g)
    assert not res_g.passed
    assert "invalid_or_missing_promql_gauge_agg" in res_g.failed_checks
