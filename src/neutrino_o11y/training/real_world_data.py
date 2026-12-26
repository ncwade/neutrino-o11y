"""External real-world observability + function-calling replay dataset builder.

Builds a 100% external, permissive-license Wave 4 training dataset for
`lmstudio-community/Inkling-2-Mini-MLX-4bit` -> `.fadapt` while keeping BOTH:
  - Our local 24-task eval suite (`FORBIDDEN_EVAL_SERVICES`)
  - All 64 task specs of `grafana/o11y-bench` (`o11y_bench_blocklist.json`)
strictly blind and held-out (ZERO in-house procedural MCP templates!).

Included permissive corpora (0 examples from `rmems/observability-debug-trajectories`,
skipped per upstream `intended_use: research_only` / `project_training_policy: blocked`):
  1. `erayack/PromQL-Repair-10K` (CC-BY-4.0) — syntax/semantic PromQL repair
  2. `StarsMakeGalaxy/devops-promql-sre-curated-600` (Apache-2.0) — SRE/PromQL Q&A
     (`<Thinking>...</Thinking>` stripped for concise direct responses)
  3. `sandersaarond/Grafana-Community-Dashboards` (CC0-1.0) — real community
     Grafana dashboard JSONs with validated non-overlapping 24-col `gridPos` & PromQL
  4. `NousResearch/hermes-function-calling-v1` (Apache-2.0) — general multi-turn
     tool-calling replay (~20–25% of dataset to prevent forgetting/loops)

LICENSE COMPLIANCE (Fermion Community License 1.1 §4.1):
Zero Neutrino-2 / Fermion outputs are ever allowed.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from neutrino_o11y.training.dataset_prep import (
    assert_clean_license,
    normalize_tool_call_args,
)
from neutrino_o11y.training.synth_data import (
    FORBIDDEN_EVAL_SERVICES,
    validate_dashboard,
    validate_promql,
)

# Reject skipped upstream research-only / frontier-model datasets too.
# Ordered tuple ensures deterministic reason reporting across PYTHONHASHSEED values.
BLOCKED_SOURCES = ("rmems", "observability-debug-trajectories", "grok-4.6", "neutrino", "fermion")

THINKING_TAG_RE = re.compile(r"<Thinking>.*?</Thinking>", re.DOTALL | re.IGNORECASE)
ANCHOR_PREFIX_RE = re.compile(r"^\[DEVOPS TELEMETRY ANCHOR[^\]]*\]\s*(?:Task:\s*)?", re.IGNORECASE)
HERMES_TOOLS_RE = re.compile(r"<tools>\s*(.*?)\s*</tools>", re.DOTALL)
HERMES_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)

# Distinctive slug stems from grafana/o11y-bench/tasks-spec that are unlikely to
# collide with generic Prometheus vocabulary.
GENERIC_STOPWORDS = frozenset(
    {
        "yaml", "add", "and", "api", "audit", "check", "create", "dashboard",
        "dashboarding", "details", "error", "find", "for", "get", "grafana",
        "inspect", "investigation", "list", "logql", "logs", "loki", "multi",
        "overview", "panels", "peak", "prometheus", "promql", "queries", "query",
        "requests", "review", "service", "services", "slow", "stage", "tempo",
        "trace", "traceql", "traces", "variable", "vs", "with", "analysis",
        "assessment", "events", "health", "incident", "pipeline", "rate",
        "burn", "latency", "user", "datasources", "deployment", "annotation",
    }
)


def strip_thinking_and_anchor(text: str) -> str:
    """Remove `<Thinking>...</Thinking>` blocks and anchor tags for concise responses."""
    cleaned = THINKING_TAG_RE.sub("", text).strip()
    cleaned = ANCHOR_PREFIX_RE.sub("", cleaned).strip()
    # Strip redundant leading label like "Telemetry Standard:" only if concise body follows
    return cleaned


def load_o11y_bench_phrases(blocklist_path: Path | None) -> set[str]:
    """Derive distinctive anti-contamination phrases from grafana/o11y-bench task names."""
    if blocklist_path is None or not blocklist_path.exists():
        return set()
    data = json.loads(blocklist_path.read_text(encoding="utf-8"))
    phrases: set[str] = set()
    for name in data.get("task_names", []):
        stem = name.lower().removesuffix(".yaml").removesuffix(".yml")
        if len(stem) >= 8:
            phrases.add(stem)
        # Also extract hyphenated bigrams of non-generic tokens (e.g. "cache-refresh", "retry-backlog")
        toks = [t for t in re.split(r"[-_]+", stem) if t and t not in GENERIC_STOPWORDS]
        for i in range(len(toks) - 1):
            pair = f"{toks[i]}-{toks[i + 1]}"
            if len(pair) >= 9:
                phrases.add(pair)
    return phrases


def is_contaminated(
    record: dict[str, Any],
    forbidden_terms: set[str] | frozenset[str] = FORBIDDEN_EVAL_SERVICES,
    o11y_bench_phrases: set[str] | frozenset[str] = frozenset(),
) -> str | None:
    """Return the matched forbidden term/phrase if contaminated, else None."""
    assert_clean_license(record)
    source = str(record.get("source", "")).lower()
    for b in BLOCKED_SOURCES:
        if b in source:
            return f"blocked_source:{b}"

    blob = json.dumps(record.get("messages", [])).lower()
    for term in forbidden_terms:
        t = term.strip().lower()
        if not t:
            continue
        pat = rf"(?<![a-z0-9_-]){re.escape(t)}(?![a-z0-9_-])"
        if re.search(pat, blob):
            return f"eval:{t}"
    for phrase in o11y_bench_phrases:
        if phrase in blob or phrase.replace("-", " ") in blob or phrase.replace("-", "_") in blob:
            return f"o11y_bench:{phrase}"
    return None


def parse_promql_repair(
    jsonl_path: Path,
    max_samples: int = 800,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Convert erayack/PromQL-Repair-10K (CC-BY-4.0) into verified concise repair turns."""
    rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(seed)
    by_family: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        q = str(r.get("correct_query", "")).strip()
        if not q:
            continue
        try:
            if not validate_promql(q):
                continue
        except Exception:
            continue
        by_family.setdefault(str(r.get("family", "general")), []).append(r)

    per_fam = max(1, max_samples // max(1, len(by_family)))
    out: list[dict[str, Any]] = []
    for fam in sorted(by_family):
        bucket = by_family[fam]
        rng.shuffle(bucket)
        for r in bucket[:per_fam]:
            broken = str(r.get("broken_query", "")).strip()
            fixed = str(r["correct_query"]).strip()
            intent = str(r.get("intent", "")).strip()
            err_types = ", ".join(r.get("error_types") or [fam])
            if fam == "unchanged" or broken == fixed:
                user = f"Verify whether this PromQL query matches the intent and return the valid expression.\nIntent: {intent}\nQuery: `{broken}`"
                asst = f"The query is already valid and matches the intent:\n```promql\n{fixed}\n```"
            else:
                user = f"Fix this PromQL query ({err_types} issue) to match the intent.\nIntent: {intent}\nBroken query: `{broken}`"
                asst = f"Fixed PromQL ({err_types}):\n```promql\n{fixed}\n```"
            out.append(
                {
                    "id": f"ext-promql-repair-{r.get('id', len(out))}",
                    "source": "erayack/PromQL-Repair-10K",
                    "license": "cc-by-4.0",
                    "task_category": "promql_repair",
                    "messages": [
                        {"role": "system", "content": "You are a concise Prometheus/PromQL SRE assistant. Return valid, syntactically verified PromQL directly."},
                        {"role": "user", "content": user},
                        {"role": "assistant", "content": asst},
                    ],
                }
            )
    rng.shuffle(out)
    return out[:max_samples]


def parse_stars_promql(parquet_path: Path, max_samples: int = 500, seed: int = 42) -> list[dict[str, Any]]:
    """Convert StarsMakeGalaxy/devops-promql-sre-curated-600 (Apache-2.0) into concise Q&A turns."""
    import pyarrow.parquet as pq

    rows = pq.read_table(parquet_path).to_pylist()
    rng = random.Random(seed)
    rng.shuffle(rows)
    out: list[dict[str, Any]] = []
    for i, r in enumerate(rows):
        msgs = r.get("messages") or []
        if len(msgs) < 3:
            continue
        user_txt = strip_thinking_and_anchor(str(msgs[1].get("content", "")))
        asst_txt = strip_thinking_and_anchor(str(msgs[2].get("content", "")))
        if not user_txt or not asst_txt or len(asst_txt) < 15:
            continue
        out.append(
            {
                "id": f"ext-stars-promql-{i:04d}",
                "source": "StarsMakeGalaxy/devops-promql-sre-curated-600",
                "license": "apache-2.0",
                "task_category": "promql_sre_qa",
                "messages": [
                    {"role": "system", "content": "You are a concise Cloud Infrastructure and SRE Telemetry assistant. Answer directly and accurately without verbose preamble."},
                    {"role": "user", "content": user_txt},
                    {"role": "assistant", "content": asst_txt},
                ],
            }
        )
        if len(out) >= max_samples:
            break
    return out


def _compact_panel(panel: dict[str, Any], ds_uid: str = "prometheus-main") -> dict[str, Any]:
    """Strip noisy Grafana export metadata while keeping schema-valid panel fields."""
    targets = []
    for idx, t in enumerate(panel.get("targets") or []):
        ref = t.get("refId") or chr(ord("A") + idx)
        targets.append({"refId": str(ref), "expr": str(t["expr"]).strip()})
    out: dict[str, Any] = {
        "id": int(panel["id"]),
        "title": str(panel.get("title") or f"Panel {panel['id']}"),
        "type": str(panel.get("type") or "timeseries"),
        "datasource": {"type": "prometheus", "uid": ds_uid},
        "gridPos": {k: int(panel["gridPos"][k]) for k in ("x", "y", "w", "h")},
        "targets": targets,
    }
    fc = panel.get("fieldConfig")
    if isinstance(fc, dict) and isinstance(fc.get("defaults"), dict):
        d: dict[str, Any] = {}
        if isinstance(fc["defaults"].get("unit"), str) and fc["defaults"]["unit"]:
            d["unit"] = fc["defaults"]["unit"]
        th = fc["defaults"].get("thresholds")
        if isinstance(th, dict) and isinstance(th.get("steps"), list) and th["steps"]:
            d["thresholds"] = {"mode": th.get("mode", "absolute"), "steps": th["steps"][:4]}
        if d:
            out["fieldConfig"] = {"defaults": d}
    return out


def parse_grafana_dashboards(
    csv_path: Path,
    max_samples: int = 350,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Extract compact, validated, zero-overlap 24-col community dashboards (CC0-1.0)."""
    csv.field_size_limit(sys.maxsize)
    candidates: list[tuple[int, dict[str, Any], str]] = []

    with csv_path.open("r", encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            jraw = row.get("json") or ""
            if not jraw:
                continue
            try:
                d = json.loads(jraw)
            except Exception:
                continue
            if not isinstance(d, dict):
                continue
            panels_raw = d.get("panels")
            if not isinstance(panels_raw, list):
                continue
            # Keep compact dashboards (1..4 non-row panels) with valid PromQL & zero overlaps
            clean_panels: list[dict[str, Any]] = []
            seen_ids: set[int] = set()
            ok = True
            for p in panels_raw:
                if not isinstance(p, dict) or p.get("type") == "row":
                    continue
                if len(clean_panels) >= 4:
                    ok = False
                    break
                pid = p.get("id")
                if not isinstance(pid, int) or pid in seen_ids:
                    ok = False
                    break
                gp = p.get("gridPos")
                if not isinstance(gp, dict) or not all(isinstance(gp.get(k), int) for k in ("x", "y", "w", "h")):
                    ok = False
                    break
                targets = p.get("targets")
                if not isinstance(targets, list) or not targets:
                    ok = False
                    break
                valid_targets = True
                for t in targets:
                    expr = t.get("expr") if isinstance(t, dict) else None
                    if not isinstance(expr, str) or not expr.strip() or "$" in expr:
                        valid_targets = False
                        break
                    try:
                        validate_promql(expr)
                    except Exception:
                        valid_targets = False
                        break
                if not valid_targets:
                    ok = False
                    break
                seen_ids.add(pid)
                clean_panels.append(_compact_panel(p))
            if not ok or not clean_panels:
                continue
            title = str(d.get("title") or row.get("name") or "").strip()
            if not title:
                continue
            uid = re.sub(r"[^a-z0-9-]+", "-", f"gcom-{row.get('id', 'x')}-{title.lower()}").strip("-")[:40]
            dash = {"uid": uid, "title": title, "schemaVersion": 39, "panels": clean_panels}
            try:
                validate_dashboard(dash)
            except Exception:
                continue
            # Keep serialized dashboard compact so training fits comfortably in max_seq=2560
            dash_json = json.dumps(dash, separators=(",", ":"))
            if len(dash_json) > 2200:
                continue
            downloads = int(row.get("downloads") or 0) if str(row.get("downloads") or "").isdigit() else 0
            candidates.append((downloads, dash, str(row.get("id", ""))))

    # Prioritize highest-download community dashboards, then shuffle within slice
    candidates.sort(key=lambda item: item[0], reverse=True)
    selected = candidates[:max_samples]
    rng = random.Random(seed)
    rng.shuffle(selected)

    update_tool = [
        {
            "type": "function",
            "function": {
                "name": "update_dashboard",
                "description": "Create or update a Grafana dashboard JSON model.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "dashboard": {"type": "object"},
                        "message": {"type": "string"},
                        "overwrite": {"type": "boolean"},
                    },
                    "required": ["dashboard"],
                },
            },
        }
    ]
    out: list[dict[str, Any]] = []
    for downloads, dash, gid in selected:
        panel_titles = ", ".join(p["title"] for p in dash["panels"])
        user = (
            f"Create a compact Grafana dashboard (uid `{dash['uid']}`, title `{dash['title']}`) "
            f"on datasource `prometheus-main` with non-overlapping 24-column `gridPos` panels for: {panel_titles}."
        )
        out.append(
            {
                "id": f"ext-gcom-dash-{gid}",
                "source": "sandersaarond/Grafana-Community-Dashboards",
                "license": "cc0-1.0",
                "task_category": "grafana_dashboard",
                "tools": update_tool,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a Grafana SRE assistant. Emit valid, compact dashboard JSON directly to "
                            "`update_dashboard` with non-overlapping 24-column `gridPos`, valid datasource UIDs, and valid PromQL."
                        ),
                    },
                    {"role": "user", "content": user},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": f"call_gcom_{gid}",
                                "type": "function",
                                "function": {
                                    "name": "update_dashboard",
                                    "arguments": {
                                        "dashboard": dash,
                                        "message": f"Create {dash['title']} dashboard",
                                        "overwrite": True,
                                    },
                                },
                            }
                        ],
                    },
                ],
                "metadata": {"downloads": downloads, "panel_count": len(dash["panels"])},
            }
        )
    return out


def parse_hermes_fc(json_path: Path, max_samples: int = 500, seed: int = 42) -> list[dict[str, Any]]:
    """Convert NousResearch/hermes-function-calling-v1 (Apache-2.0) into Inkling2 tool-calling turns."""
    rows = json.loads(json_path.read_text(encoding="utf-8"))
    rng = random.Random(seed)
    rng.shuffle(rows)
    out: list[dict[str, Any]] = []

    for r in rows:
        convs = r.get("conversations") or []
        if len(convs) < 3:
            continue
        tools: list[dict[str, Any]] = []
        raw_tools = r.get("tools")
        if isinstance(raw_tools, str) and raw_tools.strip():
            try:
                parsed_tools = json.loads(raw_tools)
                if isinstance(parsed_tools, list):
                    tools = parsed_tools
            except json.JSONDecodeError:
                tools = []
        elif isinstance(raw_tools, list):
            tools = raw_tools

        messages: list[dict[str, Any]] = []
        valid = True
        tc_counter = 0
        last_tool_name = "tool"
        for turn in convs:
            role_raw = turn.get("from", "")
            val = str(turn.get("value", ""))
            if role_raw == "system":
                if not tools:
                    m = HERMES_TOOLS_RE.search(val)
                    if m:
                        try:
                            pt = json.loads(m.group(1))
                            if isinstance(pt, list):
                                tools = pt
                        except json.JSONDecodeError:
                            pass
                clean_sys = HERMES_TOOLS_RE.sub("", val).strip()
                messages.append({"role": "system", "content": clean_sys or "You are a helpful tool-calling assistant."})
            elif role_raw == "human":
                messages.append({"role": "user", "content": val.strip()})
            elif role_raw == "gpt":
                tcs = []
                for block in HERMES_TOOL_CALL_RE.findall(val):
                    try:
                        obj = json.loads(block.strip())
                    except json.JSONDecodeError:
                        valid = False
                        break
                    name = obj.get("name")
                    args = obj.get("arguments", {})
                    if not name or not isinstance(args, dict):
                        valid = False
                        break
                    tc_counter += 1
                    last_tool_name = str(name)
                    tcs.append(
                        {
                            "id": f"call_h_{tc_counter}",
                            "type": "function",
                            "function": {"name": str(name), "arguments": args},
                        }
                    )
                if not valid:
                    break
                text = HERMES_TOOL_CALL_RE.sub("", val).strip()
                msg: dict[str, Any] = {"role": "assistant", "content": text}
                if tcs:
                    msg["tool_calls"] = tcs
                messages.append(normalize_tool_call_args(msg, args_as_dict=True))
            elif role_raw == "tool":
                messages.append({"role": "tool", "name": last_tool_name, "content": val.strip()})
            else:
                valid = False
                break

        if not valid or not tools or len(messages) < 3 or messages[-1]["role"] != "assistant":
            continue
        # Reject overly long replay sequences to keep training fast & memory-safe
        if len(json.dumps(messages)) + len(json.dumps(tools)) > 7500:
            continue
        out.append(
            {
                "id": f"ext-hermes-fc-{r.get('id', len(out))}",
                "source": "NousResearch/hermes-function-calling-v1",
                "license": "apache-2.0",
                "task_category": "general_tool_replay",
                "tools": tools,
                "messages": messages,
            }
        )
        if len(out) >= max_samples:
            break
    return out


def describe_logql(expr: str) -> str:
    """Create a concise, accurate natural-language prompt describing a real LogQL query."""
    features = []
    if "| json" in expr:
        features.append("JSON log parsing")
    if "| logfmt" in expr:
        features.append("logfmt parsing")
    if "| regexp" in expr:
        features.append("regexp field extraction")
    if "| unwrap" in expr:
        features.append("metric unwrap")
    if "|=" in expr:
        features.append("exact line filtering")
    if "|~" in expr:
        features.append("regex line filtering")
    if "count_over_time" in expr:
        features.append("count_over_time aggregation")
    if re.search(r"\brate\s*\(", expr):
        features.append("rate calculation")
    if "sum by" in expr:
        features.append("grouped sum")
    if "bytes_over_time" in expr or "bytes_rate" in expr:
        features.append("byte volume metric")
    if "line_format" in expr:
        features.append("line_format templating")
    labels = re.findall(r'([a-zA-Z_][a-zA-Z0-9_]*)\s*=~?\s*"([^"]{1,40})"', expr[:120])
    lbl_desc = ", ".join(f'{k}="{v}"' for k, v in labels[:3])
    feat_txt = ", ".join(features) if features else "stream selection"
    if lbl_desc:
        return f"Write a valid LogQL query using {feat_txt} matching {lbl_desc}."
    return f"Write a valid LogQL query demonstrating {feat_txt}."


def describe_traceql(expr: str) -> str:
    """Create a concise natural-language prompt describing a real TraceQL query."""
    features = []
    if "status=error" in expr or "status = error" in expr:
        features.append("error span filtering (status=error)")
    if "duration" in expr:
        features.append("duration threshold filtering")
    if ">>" in expr:
        features.append("descendant structural operator (>>)")
    elif ">" in expr and not re.search(r"duration\s*>", expr):
        features.append("child structural operator (>)")
    if "&&" in expr:
        features.append("compound boolean conditions (&&)")
    if "||" in expr:
        features.append("OR conditions (||)")
    if "resource.service.name" in expr:
        features.append("service scoping (resource.service.name)")
    if "select(" in expr:
        features.append("select() field projection")
    if "count(" in expr or "rate(" in expr or "quantile_over_time" in expr:
        features.append("TraceQL metrics aggregation")
    if "by(" in expr:
        features.append("grouping by attribute")
    if "span." in expr or ".http." in expr or ".db." in expr:
        features.append("span attribute filtering")
    feat_txt = ", ".join(features) if features else "spanset selection"
    svcs = re.findall(r'resource\.service\.name\s*=\s*"([^"]{1,40})"', expr)
    if svcs:
        return f"Write a valid TraceQL query for service `{svcs[0]}` using {feat_txt}."
    return f"Write a valid TraceQL query using {feat_txt}."


CNCF_EXACT_NUM_SERVICES = (
    ("coredns", "kube-system", "dns"),
    ("ingress-nginx", "ingress-nginx", "http"),
    ("cert-manager", "cert-manager", "webhook"),
    ("argo-cd", "argocd", "sync"),
    ("envoy-edge", "envoy-gateway", "proxy"),
    ("thanos-query", "monitoring", "promql"),
    ("harbor-core", "harbor", "registry"),
    ("velero-worker", "velero", "backup"),
    ("flux-controller", "flux-system", "reconcile"),
    ("jaeger-collector", "tracing", "otlp"),
    ("promtail-agent", "logging", "ship"),
    ("kafka-connect", "streaming", "connector"),
    ("postgres-exporter", "db-ops", "scrape"),
    ("etcd-events", "kube-system", "raft"),
    ("istio-pilot", "istio-system", "xds"),
    ("external-dns", "kube-system", "records"),
)


def build_exact_number_grounding_traces(count: int = 900, seed: int = 2026) -> list[dict[str, Any]]:
    """Build concise multi-turn Loki/PromQL/TraceQL traces teaching exact-number reporting & stopping.

    Directly targets Wave 8's measured live failure mode: passing deterministic checks
    but omitting exact numeric counts/peaks/rates or issuing redundant extra tool calls.
    Uses ONLY disjoint CNCF services (0 overlap with local eval or `grafana/o11y-bench`).
    """
    rng = random.Random(seed)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "query_loki_logs",
                "description": "Execute a LogQL query against a Loki datasource.",
                "parameters": {
                    "type": "object",
                    "properties": {"datasourceUid": {"type": "string"}, "logql": {"type": "string"}},
                    "required": ["datasourceUid", "logql"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "query_prometheus",
                "description": "Execute a PromQL query against a Prometheus datasource.",
                "parameters": {
                    "type": "object",
                    "properties": {"datasourceUid": {"type": "string"}, "expr": {"type": "string"}},
                    "required": ["datasourceUid", "expr"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_traces",
                "description": "Search Tempo traces using TraceQL.",
                "parameters": {
                    "type": "object",
                    "properties": {"datasourceUid": {"type": "string"}, "query": {"type": "string"}},
                    "required": ["datasourceUid", "query"],
                },
            },
        },
    ]
    out: list[dict[str, Any]] = []
    for i in range(count):
        svc, ns, comp = rng.choice(CNCF_EXACT_NUM_SERVICES)
        kind = i % 3
        win = rng.choice(["5m", "15m", "30m", "1h"])
        if kind == 0:
            # Loki exact integer count / peak / breakdown
            sub = (i // 3) % 3
            ds = rng.choice(["loki-cncf-a", "loki-ops-west", "logs-platform"])
            if sub == 0:
                total = rng.randint(3, 19500)
                q = f'sum(count_over_time({{service_name="{svc}", namespace="{ns}"}} |= "error" [{win}]))'
                user = f"How many error log lines did `{svc}` emit in `{ns}` over `{win}` on Loki `{ds}`? Report the exact count and stop."
                payload = {"resultType": "vector", "result": [{"metric": {}, "value": [1752000000, str(total)]}]}
                answer = f"Exact count: **{total}** error log lines from `{svc}` (`{ns}`) over `{win}` using `{q}`."
            elif sub == 1:
                c_err = rng.randint(5, 1400)
                c_warn = rng.randint(10, 2600)
                q = f'sum by (level) (count_over_time({{app="{svc}"}} | json [{win}]))'
                user = f"Break down log counts by `level` for `{svc}` over `{win}` in `{ds}`. Cite the exact integers for each level."
                payload = {
                    "resultType": "vector",
                    "result": [
                        {"metric": {"level": "error"}, "value": [1752000000, str(c_err)]},
                        {"metric": {"level": "warn"}, "value": [1752000000, str(c_warn)]},
                    ],
                }
                answer = f"`{svc}` log counts over `{win}` (`{q}`): `error` = **{c_err}**, `warn` = **{c_warn}** (total = **{c_err + c_warn}**)."
            else:
                peak_ms = round(rng.uniform(120.5, 4820.7), 1)
                distinct_pods = rng.randint(2, 9)
                q = f'max(max_over_time({{service_name="{svc}"}} | logfmt | unwrap duration_ms [{win}]))'
                user = f"Find the exact peak `duration_ms` logged by `{svc}` over `{win}` on `{ds}`."
                payload = {"resultType": "vector", "result": [{"metric": {"pods": str(distinct_pods)}, "value": [1752000000, str(peak_ms)]}]}
                answer = f"Peak `duration_ms` for `{svc}` over `{win}` is **{peak_ms} ms** across **{distinct_pods}** pods (`{q}`)."
            tc = {"id": f"call_ex_{i}", "type": "function", "function": {"name": "query_loki_logs", "arguments": {"datasourceUid": ds, "logql": q}}}
            tname = "query_loki_logs"
        elif kind == 1:
            # PromQL exact float / integer reporting + immediate stop
            ds = rng.choice(["prom-cncf-a", "prom-ops-west"])
            val = round(rng.uniform(0.15, 98.42), 2)
            metric = f"{svc.replace('-', '_')}_ops_total"
            q = f'sum(rate({metric}{{namespace="{ns}"}}[{win}]))'
            user = f"What is the exact `{win}` operation rate for `{svc}` (`{ns}`) in `{ds}`? Answer concisely with the exact number."
            payload = {"resultType": "vector", "result": [{"metric": {}, "value": [1752000000, str(val)]}]}
            answer = f"Exact `{win}` operation rate for `{svc}` (`{ns}`): **{val} ops/s** (`{q}`)."
            tc = {"id": f"call_ex_{i}", "type": "function", "function": {"name": "query_prometheus", "arguments": {"datasourceUid": ds, "expr": q}}}
            tname = "query_prometheus"
        else:
            # TraceQL exact trace count + max duration + immediate stop
            ds = rng.choice(["tempo-cncf-a", "tempo-ops-west"])
            n_tr = rng.randint(1, 24)
            dur_ms = rng.randint(210, 4200)
            tid = f"tr-{comp}-{i:04x}"
            q = f'{{resource.service.name="{svc}" && status=error}}'
            user = f"How many error traces exist for `{svc}` in Tempo `{ds}`, and what is the slowest trace ID and duration?"
            payload = {"total": n_tr, "traces": [{"traceID": tid, "rootServiceName": svc, "durationMs": dur_ms, "status": "ERROR"}]}
            answer = f"Found **{n_tr}** error traces for `{svc}` (`{q}`). Slowest returned trace: `{tid}` (**{dur_ms} ms**)."
            tc = {"id": f"call_ex_{i}", "type": "function", "function": {"name": "search_traces", "arguments": {"datasourceUid": ds, "query": q}}}
            tname = "search_traces"

        out.append(
            {
                "id": f"ext-exact-num-{i:04d}",
                "source": "cncf-exact-number-grounding",
                "license": "apache-2.0",
                "task_category": "exact_number_grounding",
                "tools": tools,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a concise cloud-native observability SRE assistant. Once a tool returns the answer, "
                            "stop calling tools immediately and cite the exact integer/float numbers verbatim in 1-2 sentences."
                        ),
                    },
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": "", "tool_calls": [tc]},
                    {"role": "tool", "name": tname, "content": json.dumps(payload, separators=(",", ":"))},
                    {"role": "assistant", "content": answer},
                ],
            }
        )
    return out


def build_real_world_dataset(
    raw_dir: Path,
    output_dir: Path,
    blocklist_path: Path | None = None,
    promql_repair_max: int = 800,
    stars_max: int = 500,
    dash_max: int = 350,
    hermes_max: int = 450,
    valid_ratio: float = 0.06,
    seed: int = 2026,
) -> dict[str, Any]:
    """Build deduplicated, anti-contaminated real-world Wave 4 train/valid splits."""
    o11y_phrases = load_o11y_bench_phrases(blocklist_path)
    raw_groups = {
        "promql_repair": parse_promql_repair(raw_dir / "promql_repair" / "train.jsonl", promql_repair_max, seed),
        "stars_promql": parse_stars_promql(raw_dir / "stars_promql" / "data" / "train-00000-of-00001.parquet", stars_max, seed),
        "grafana_dash": parse_grafana_dashboards(raw_dir / "grafana_dash" / "grafana-community-dashboards-06-06-23.csv", dash_max, seed),
        "hermes_fc": parse_hermes_fc(raw_dir / "hermes_fc" / "func-calling.json", hermes_max, seed),
    }

    dropped_contam: Counter[str] = Counter()
    dedup_seen: set[str] = set()
    deduped = 0
    kept: list[dict[str, Any]] = []

    for group_name, recs in raw_groups.items():
        for rec in recs:
            reason = is_contaminated(rec, FORBIDDEN_EVAL_SERVICES, o11y_phrases)
            if reason is not None:
                dropped_contam[reason.split(":", 1)[0]] += 1
                continue
            fp = json.dumps([m.get("content", "") for m in rec["messages"] if m["role"] in ("user", "assistant")], sort_keys=True)
            if fp in dedup_seen:
                deduped += 1
                continue
            dedup_seen.add(fp)
            kept.append(rec)

    rng = random.Random(seed)
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for rec in kept:
        by_cat.setdefault(rec["task_category"], []).append(rec)

    train: list[dict[str, Any]] = []
    valid: list[dict[str, Any]] = []
    for cat in sorted(by_cat):
        bucket = by_cat[cat]
        rng.shuffle(bucket)
        n_val = max(2, int(round(len(bucket) * valid_ratio))) if len(bucket) >= 10 else 0
        valid.extend(bucket[:n_val])
        train.extend(bucket[n_val:])

    rng.shuffle(train)
    rng.shuffle(valid)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r, separators=(",", ":")) for r in train) + "\n", encoding="utf-8"
    )
    (output_dir / "valid.jsonl").write_text(
        "\n".join(json.dumps(r, separators=(",", ":")) for r in valid) + "\n", encoding="utf-8"
    )

    cat_counts = dict(sorted(Counter(r["task_category"] for r in kept).items()))
    total = len(kept)
    replay_n = cat_counts.get("general_tool_replay", 0)
    o11y_n = total - replay_n

    manifest = {
        "output_dir": str(output_dir),
        "total_kept": total,
        "train_count": len(train),
        "valid_count": len(valid),
        "o11y_count": o11y_n,
        "o11y_pct": round(100.0 * o11y_n / max(1, total), 1),
        "replay_count": replay_n,
        "replay_pct": round(100.0 * replay_n / max(1, total), 1),
        "category_counts": cat_counts,
        "source_counts": dict(sorted(Counter(r["source"] for r in kept).items())),
        "license_counts": dict(sorted(Counter(r["license"] for r in kept).items())),
        "raw_extracted_counts": {k: len(v) for k, v in raw_groups.items()},
        "dropped_contamination": dict(dropped_contam),
        "deduped": deduped,
        "local_eval_terms_checked": len(FORBIDDEN_EVAL_SERVICES),
        "o11y_bench_phrases_checked": len(o11y_phrases),
        "skipped_corpora": ["rmems/observability-debug-trajectories (upstream intended_use=research_only, project_training_policy=blocked)"],
        "in_house_procedural_pct": 0.0,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build external real-world Wave 4 dataset.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/real_world_o11y/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/real_world_o11y/prepared"))
    parser.add_argument("--blocklist", type=Path, default=Path("data/real_world_o11y/o11y_bench_blocklist.json"))
    parser.add_argument("--promql-repair-max", type=int, default=800)
    parser.add_argument("--stars-max", type=int, default=500)
    parser.add_argument("--dash-max", type=int, default=350)
    parser.add_argument("--hermes-max", type=int, default=450)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)

    manifest = build_real_world_dataset(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        blocklist_path=args.blocklist,
        promql_repair_max=args.promql_repair_max,
        stars_max=args.stars_max,
        dash_max=args.dash_max,
        hermes_max=args.hermes_max,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
