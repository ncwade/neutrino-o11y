"""Unit tests for ProceduralO11yEnv (200 deterministic uncontaminated tasks)."""

from __future__ import annotations

import json
from collections import Counter

import pytest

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


def test_generates_200_deterministic_uncontaminated_tasks():
    tasks_a = generate_procedural_tasks(seed=2026, n_per_category=50)
    tasks_b = generate_procedural_tasks(seed=2026, n_per_category=50)

    assert len(tasks_a) == 200
    counts = Counter(t.category for t in tasks_a)
    assert set(counts.keys()) == set(ALL_PROCEDURAL_CATEGORIES)
    for cat in ALL_PROCEDURAL_CATEGORIES:
        assert counts[cat] == 50

    # Deterministic reproducibility
    assert [t.task_id for t in tasks_a] == [t.task_id for t in tasks_b]
    assert [t.prompt for t in tasks_a] == [t.prompt for t in tasks_b]
    assert [t.metadata for t in tasks_a] == [t.metadata for t in tasks_b]

    # Explicit anti-contamination check
    local_terms, o11y_phrases = _get_blocklist()
    assert len(local_terms) >= 10
    for t in tasks_a:
        assert_task_uncontaminated(t, local_terms, o11y_phrases)


def test_oracle_scores_100_percent_all_200_tasks():
    tasks = generate_procedural_tasks(seed=2026, n_per_category=50)
    failures = []
    for task in tasks:
        msgs, sess = _replay_oracle(task)
        res = task.grade(msgs, sess)
        if not res.passed or res.score != 1.0:
            failures.append((task.task_id, task.category, res.score, res.failed_checks))
    assert not failures, f"Oracle failed {len(failures)}/200 tasks: {failures[:10]}"


def test_dashboard_extend_adversarial_clobber_and_patch():
    task = generate_procedural_tasks(seed=7, n_per_category=2)[0]
    assert task.category == "dashboard_extend"
    uid = task.metadata["uid"]

    # Adversarial 1: overwrite dashboard with ONLY 1 new panel (clobbering all seeded panels!)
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


def test_logql_aggregate_adversarial_raw_truncation_fails():
    tasks = generate_procedural_tasks(seed=2026, n_per_category=5)
    logql_tasks = [t for t in tasks if t.category == "logql_aggregate"]
    for t in logql_tasks:
        sess = t.reset()
        # Agent executes raw stream query (truncated at 50!) instead of metric aggregation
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


def test_tempo_trace_ms_adversarial_truncation_and_unit_errors_fail():
    tasks = generate_procedural_tasks(seed=2026, n_per_category=3)
    tempo_task = next(t for t in tasks if t.category == "tempo_trace_ms")
    tid = tempo_task.metadata["trace_id"]
    dur_ms = tempo_task.metadata["leaf_dur_ms"]
    leaf_svc = tempo_task.metadata["leaf_svc"]
    leaf_op = tempo_task.metadata["leaf_op"]

    # Truncated traceID (12 chars) MUST fail
    sess1 = tempo_task.reset()
    sess1.call_tool("get_trace", {"traceId": tid})
    r1 = tempo_task.grade(
        [{"role": "user", "content": tempo_task.prompt}, {"role": "assistant", "content": f"Trace {tid[:12]} failed in {leaf_svc} {leaf_op} taking {dur_ms} ms."}],
        sess1,
    )
    assert not r1.passed
    assert "missing_full_32hex_trace_id" in r1.failed_checks

    # Raw nanoseconds (1_000_000x slip) MUST fail
    sess2 = tempo_task.reset()
    sess2.call_tool("get_trace", {"traceId": tid})
    r2 = tempo_task.grade(
        [{"role": "user", "content": tempo_task.prompt}, {"role": "assistant", "content": f"Trace {tid} failed in {leaf_svc} {leaf_op} taking {int(dur_ms * 1_000_000)} ns."}],
        sess2,
    )
    assert not r2.passed
    assert any(c.startswith("wrong_child_span_ms_") for c in r2.failed_checks)

    # 1000x ms/s slip MUST fail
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
    sess = rca_task.reset()
    false_lead = rca_task.metadata["false_lead"]
    res = rca_task.grade(
        [
            {"role": "user", "content": rca_task.prompt},
            {"role": "assistant", "content": f"I think {false_lead} is the root cause based on warning logs."},
        ],
        sess,
    )
    assert not res.passed
    assert res.score < 0.5
    assert "insufficient_signals_queried" in res.failed_checks
    assert any(c.startswith("missing_culprit_") for c in res.failed_checks)
