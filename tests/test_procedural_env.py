"""Unit tests for ProceduralO11yEnv (400 deterministic uncontaminated 5-pillar tasks)."""

from __future__ import annotations

import json
from collections import Counter

from neutrino_o11y.grading.procedural_env import (
    ALL_PROCEDURAL_CATEGORIES,
    DEFAULT_COUNTS_BY_CATEGORY,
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


def test_generates_400_deterministic_uncontaminated_tasks():
    tasks_a = generate_procedural_tasks(seed=2026)
    tasks_b = generate_procedural_tasks(seed=2026)

    assert len(tasks_a) == 400
    counts = Counter(t.category for t in tasks_a)
    assert set(counts.keys()) == set(ALL_PROCEDURAL_CATEGORIES)
    assert dict(counts) == DEFAULT_COUNTS_BY_CATEGORY
    assert counts["dashboard_extend"] == 120
    assert counts["logql_aggregate"] == 80
    assert counts["multi_signal_rca"] == 80
    assert counts["promql_query"] == 60
    assert counts["tempo_trace_ms"] == 60

    # Deterministic reproducibility
    assert [t.task_id for t in tasks_a] == [t.task_id for t in tasks_b]
    assert [t.prompt for t in tasks_a] == [t.prompt for t in tasks_b]
    assert [t.metadata for t in tasks_a] == [t.metadata for t in tasks_b]

    # Backward-compatible uniform n_per_category and custom counts_by_category
    uni = generate_procedural_tasks(seed=2026, n_per_category=2)
    assert len(uni) == 10
    custom = generate_procedural_tasks(seed=2026, counts_by_category={"dashboard_extend": 3, "promql_query": 2})
    assert len(custom) == 5

    # Explicit anti-contamination check across all 400 tasks
    local_terms, o11y_phrases = _get_blocklist()
    assert len(local_terms) >= 10
    for t in tasks_a:
        assert_task_uncontaminated(t, local_terms, o11y_phrases)


def test_oracle_scores_100_percent_all_400_tasks():
    tasks = generate_procedural_tasks(seed=2026)
    assert len(tasks) == 400
    failures = []
    for task in tasks:
        msgs, sess = _replay_oracle(task)
        res = task.grade(msgs, sess)
        if not res.passed or res.score != 1.0:
            failures.append((task.task_id, task.category, res.score, res.failed_checks))
    assert not failures, f"Oracle failed {len(failures)}/400 tasks: {failures[:10]}"


def test_dashboard_range_patch_v15_and_bare_max_fails():
    all_dash = generate_procedural_tasks(seed=2026, counts_by_category={"dashboard_extend": 120})
    r_task = all_dash[100]
    assert r_task.task_id == "proc-dash-101"
    assert r_task.metadata.get("range_patch_v15") is True
    uid = r_task.metadata["uid"]
    svc = r_task.metadata["service"]
    peer = r_task.metadata["peer_service"]
    metric = r_task.metadata["metric"]

    # Oracle uses concise surgical patch_dashboard + get_dashboard_by_uid verify
    oracle = r_task.oracle_trajectory()
    call_seq = [
        tc["function"]["name"]
        for m in oracle
        if m.get("role") == "assistant"
        for tc in (m.get("tool_calls") or [])
    ]
    assert call_seq == ["get_dashboard_by_uid", "patch_dashboard", "get_dashboard_by_uid"]
    # Verify oracle patch_dashboard call is concise (< 1.8k approx tokens)
    patch_call = next(
        tc for m in oracle if m.get("role") == "assistant" for tc in (m.get("tool_calls") or []) if tc["function"]["name"] == "patch_dashboard"
    )
    assert len(patch_call["function"]["arguments"]) // 4 < 1800

    # Adversarial: bare instant max(<metric>) (missing [$__range]) MUST fail!
    sess_bad = r_task.reset()
    dash0 = json.loads(sess_bad.call_tool("get_dashboard_by_uid", {"uid": uid}))["dashboard"]
    next_y = max(p["gridPos"]["y"] + p["gridPos"]["h"] for p in dash0["panels"])
    next_id = max(p["id"] for p in dash0["panels"]) + 1
    bad_ops = [
        {"op": "add", "path": "/panels/-", "value": {
            "id": next_id, "title": r_task.metadata["cmp_panel"], "type": "timeseries",
            "datasource": {"type": "prometheus", "uid": "prom-telemetry"},
            "gridPos": {"x": 0, "y": next_y, "w": 24, "h": 8},
            "targets": [{"refId": "A", "expr": f'{metric}{{service=~"{svc}|{peer}"}}'}],
        }},
        {"op": "add", "path": "/panels/-", "value": {
            "id": next_id + 1, "title": r_task.metadata["peak_panel"], "type": "stat",
            "datasource": {"type": "prometheus", "uid": "prom-telemetry"},
            "gridPos": {"x": 0, "y": next_y + 8, "w": 12, "h": 6},
            "targets": [{"refId": "A", "expr": f'max({metric}{{service="{svc}"}})'}],
        }},
        {"op": "add", "path": "/panels/-", "value": {
            "id": next_id + 2, "title": r_task.metadata["ratio_panel"], "type": "stat",
            "datasource": {"type": "prometheus", "uid": "prom-telemetry"},
            "gridPos": {"x": 12, "y": next_y + 8, "w": 12, "h": 6},
            "targets": [{"refId": "A", "expr": f'max({metric}{{service="{svc}"}}) / max({metric}{{service="{peer}"}})'}],
        }},
    ]
    sess_bad.call_tool("patch_dashboard", {"uid": uid, "operations": bad_ops})
    res_bad = r_task.grade(
        [{"role": "user", "content": r_task.prompt}, {"role": "assistant", "content": f"Patched {uid} {r_task.metadata['peak_panel']}"}],
        sess_bad,
    )
    assert not res_bad.passed
    assert "missing_or_invalid_peak_range_stat_panel" in res_bad.failed_checks
    assert "missing_or_invalid_ratio_range_stat_panel" in res_bad.failed_checks

    # Both [${__range}] and [$__range] forms are accepted via full update_dashboard too
    sess_ok = r_task.reset()
    dash1 = json.loads(sess_ok.call_tool("get_dashboard_by_uid", {"uid": uid}))["dashboard"]
    dash1["panels"].extend([
        {"id": next_id, "title": r_task.metadata["cmp_panel"], "type": "timeseries", "datasource": {"type": "prometheus", "uid": "prom-telemetry"}, "gridPos": {"x": 0, "y": next_y, "w": 24, "h": 8}, "targets": [{"refId": "A", "expr": f'{metric}{{service=~"{svc}|{peer}"}}'}]},
        {"id": next_id + 1, "title": r_task.metadata["peak_panel"], "type": "stat", "datasource": {"type": "prometheus", "uid": "prom-telemetry"}, "gridPos": {"x": 0, "y": next_y + 8, "w": 12, "h": 6}, "targets": [{"refId": "A", "expr": f'max_over_time({metric}{{service="{svc}"}}[${{__range}}])'}]},
        {"id": next_id + 2, "title": r_task.metadata["ratio_panel"], "type": "stat", "datasource": {"type": "prometheus", "uid": "prom-telemetry"}, "gridPos": {"x": 12, "y": next_y + 8, "w": 12, "h": 6}, "targets": [{"refId": "A", "expr": f'max_over_time({metric}{{service="{svc}"}}[${{__range}}]) / max_over_time({metric}{{service="{peer}"}}[${{__range}}])'}]},
    ])
    sess_ok.call_tool("update_dashboard", {"dashboard": dash1})
    res_ok = r_task.grade(
        [{"role": "user", "content": r_task.prompt}, {"role": "assistant", "content": f"Updated {uid} {r_task.metadata['peak_panel']}"}],
        sess_ok,
    )
    assert res_ok.passed, res_ok.failed_checks


def test_dashboard_extend_adversarial_clobber_annotation_and_patch():
    all_dash = generate_procedural_tasks(seed=2026, counts_by_category={"dashboard_extend": 100})
    task = all_dash[0]
    uid = task.metadata["uid"]

    # Adversarial 1: overwrite dashboard with ONLY 1 new panel (clobbering seeded panels)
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

    # Adversarial 2: Wave 14 multi-panel + annotation task missing new annotation & deleting existing annotation
    v14_task = next(t for t in all_dash[60:] if t.metadata.get("multi_panel_v14"))
    v14_uid = v14_task.metadata["uid"]
    oracle_v14 = v14_task.oracle_trajectory()
    # Oracle MUST verify saved dashboard via post-save get_dashboard_by_uid
    read_calls = [
        tc["function"]["name"]
        for m in oracle_v14
        if m.get("role") == "assistant"
        for tc in (m.get("tool_calls") or [])
    ]
    assert read_calls == ["get_dashboard_by_uid", "update_dashboard", "get_dashboard_by_uid"]

    sess_v14 = v14_task.reset()
    dash_v14 = json.loads(sess_v14.call_tool("get_dashboard_by_uid", {"uid": v14_uid}))["dashboard"]
    dash_v14["annotations"] = {"list": []}  # wipe annotations!
    dash_v14["templating"] = {"list": []}  # wipe templating!
    sess_v14.call_tool("update_dashboard", {"dashboard": dash_v14})
    res_v14 = v14_task.grade([{"role": "user", "content": v14_task.prompt}, {"role": "assistant", "content": f"Updated {v14_uid} {v14_task.metadata['new_panel']}"}], sess_v14)
    assert not res_v14.passed
    assert "missing_annotation" in res_v14.failed_checks
    assert "seeded_annotation_deleted" in res_v14.failed_checks
    assert "templating_variable_deleted" in res_v14.failed_checks
    assert "missing_or_invalid_second_prom_panel" in res_v14.failed_checks

    # Verify patch_dashboard preserves seeded panels intact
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


def test_logql_aggregate_adversarial_truncation_parser_and_v14_modes():
    logql_tasks = generate_procedural_tasks(seed=2026, counts_by_category={"logql_aggregate": 80})
    assert {t.metadata["mode"] for t in logql_tasks[:60]} == {"count", "max", "sum_by", "regex_exclude", "parser_filter"}
    assert {t.metadata["mode"] for t in logql_tasks[60:]} == {"multi_filter", "quantile_unwrap"}

    for t in logql_tasks[:5] + logql_tasks[60:62]:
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

    pf_task = next(t for t in logql_tasks if t.metadata["mode"] == "parser_filter")
    sess_pf = pf_task.reset()
    bad_q = f'sum(count_over_time({{service="{pf_task.metadata["service"]}"}} | lag_ms > 500 | duration_ms > 500 | wait_ms > 500 | depth_items > 500 | retries > 500 [1h]))'
    err = json.loads(sess_pf.call_tool("query_loki_logs", {"logql": bad_q}))
    assert err.get("isError") is True
    assert "AFTER" in err["error"]


def test_tempo_trace_ms_adversarial_truncation_and_unit_errors_fail():
    tempo_task = generate_procedural_tasks(seed=2026, counts_by_category={"tempo_trace_ms": 3})[0]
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


def test_multi_signal_rca_adversarial_wrong_service_and_timing():
    rca_tasks = generate_procedural_tasks(seed=2026, counts_by_category={"multi_signal_rca": 80})
    rca_task = rca_tasks[0]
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

    # Wave 14 timestamp-correlation variant: claiming wrong precedence MUST fail
    t_yes = next(t for t in rca_tasks[60:] if t.metadata["preceded_spike"] is True)
    t_no = next(t for t in rca_tasks[60:] if t.metadata["preceded_spike"] is False)
    for task, bad_claim, expected_fail in [
        (t_yes, "No, it did not precede the spike.", "wrong_deploy_precedence_expected_yes"),
        (t_no, "Yes, the deploy preceded the spike.", "wrong_deploy_precedence_expected_no"),
    ]:
        msgs_bad, sess_t = _replay_oracle(task)
        # Replace final message with flipped precedence claim
        msgs_bad[-1] = {
            "role": "assistant",
            "content": (
                f"Culprit `{task.metadata['culprit']}` `{task.metadata['deploy_version']}` peak {task.metadata['peak_val']}. "
                f"{bad_claim} {task.metadata['false_lead']}, {task.metadata['healthy'][0]}, {task.metadata['healthy'][1]} are healthy."
            ),
        }
        r_t = task.grade(msgs_bad, sess_t)
        assert not r_t.passed
        assert expected_fail in r_t.failed_checks


def test_promql_query_adversarial_missing_le_and_rate_on_gauge_fail():
    prom_tasks = generate_procedural_tasks(seed=2026, counts_by_category={"promql_query": 5})
    assert {t.metadata["mode"] for t in prom_tasks} == {
        "histogram_p95",
        "histogram_p99_top",
        "error_ratio",
        "gauge_agg",
        "topk_burn",
    }

    hist_task = next(t for t in prom_tasks if t.metadata["mode"] == "histogram_p95")
    sess_h = hist_task.reset()
    bad_hist = f'histogram_quantile(0.95, sum(rate({hist_task.metadata["metric"]}{{service="{hist_task.metadata["service"]}"}}[5m])))'
    err_h = json.loads(sess_h.call_tool("query_prometheus", {"expr": bad_hist}))
    assert err_h.get("isError") is True
    assert "le" in err_h["error"]
    res_h = hist_task.grade([{"role": "user", "content": hist_task.prompt}, {"role": "assistant", "content": "0.5 seconds"}], sess_h)
    assert not res_h.passed
    assert "invalid_or_missing_promql_histogram_p95" in res_h.failed_checks

    gauge_task = next(t for t in prom_tasks if t.metadata["mode"] == "gauge_agg")
    sess_g = gauge_task.reset()
    bad_gauge = f'rate({gauge_task.metadata["metric"]}{{service="{gauge_task.metadata["service"]}"}}[5m])'
    err_g = json.loads(sess_g.call_tool("query_prometheus", {"expr": bad_gauge}))
    assert err_g.get("isError") is True
    assert "gauge" in err_g["error"].lower()
    res_g = gauge_task.grade([{"role": "user", "content": gauge_task.prompt}, {"role": "assistant", "content": "12.0"}], sess_g)
    assert not res_g.passed
    assert "invalid_or_missing_promql_gauge_agg" in res_g.failed_checks
