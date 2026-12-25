"""Deterministic Grafana Dashboard JSON state validator."""

from __future__ import annotations

from typing import Any, Sequence

from neutrino_o11y.grading.logql_traceql_checks import (
    validate_logql_syntax,
    validate_traceql_syntax,
)
from neutrino_o11y.grading.promql_checks import validate_promql_syntax
from neutrino_o11y.grading.schema import CheckResult

DEFAULT_VALID_DATASOURCE_UIDS = frozenset(
    {"prom-prod-main", "loki-prod-main", "tempo-prod-main"}
)


def _extract_ds_uid(obj: Any) -> str | None:
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        uid = obj.get("uid")
        if isinstance(uid, str) and uid:
            return uid
    return None


def _extract_ds_type(obj: Any, uid: str | None) -> str | None:
    if isinstance(obj, dict):
        t = obj.get("type")
        if isinstance(t, str) and t:
            return t.lower()
    if uid:
        u = uid.lower()
        if "prom" in u:
            return "prometheus"
        if "loki" in u:
            return "loki"
        if "tempo" in u:
            return "tempo"
    return None


def _rects_overlap(a: dict[str, Any], b: dict[str, Any]) -> bool:
    ax, ay, aw, ah = a["x"], a["y"], a["w"], a["h"]
    bx, by, bw, bh = b["x"], b["y"], b["w"], b["h"]
    return not (ax + aw <= bx or bx + bw <= ax or ay + ah <= by or by + bh <= ay)


def find_grid_overlaps(panels: list[dict[str, Any]]) -> list[tuple[Any, Any]]:
    """Return pairs of panel IDs/titles whose gridPos rectangles overlap."""
    overlaps: list[tuple[Any, Any]] = []
    valid_panels: list[tuple[Any, dict[str, int]]] = []
    for idx, p in enumerate(panels):
        if p.get("type") == "row":
            continue
        gp = p.get("gridPos")
        if isinstance(gp, dict) and all(isinstance(gp.get(k), (int, float)) for k in ("x", "y", "w", "h")):
            valid_panels.append((p.get("id", idx), gp))
    for i in range(len(valid_panels)):
        id_a, gp_a = valid_panels[i]
        for j in range(i + 1, len(valid_panels)):
            id_b, gp_b = valid_panels[j]
            if _rects_overlap(gp_a, gp_b):
                overlaps.append((id_a, id_b))
    return overlaps


def check_dashboard(
    dashboard: dict[str, Any] | None,
    *,
    valid_datasource_uids: Sequence[str] | frozenset[str] | None = None,
    expected_uid: str | None = None,
    min_panels: int = 1,
    require_units: bool = False,
    require_thresholds: bool = False,
    require_no_overlaps: bool = True,
    validate_queries: bool = True,
    required_expr_substrings: Sequence[str] = (),
    forbidden_expr_substrings: Sequence[str] = (),
    required_datasource_uids: Sequence[str] = (),
    name: str = "dashboard_state",
) -> CheckResult:
    """Validate a Grafana dashboard JSON object deterministically."""
    if not isinstance(dashboard, dict):
        return CheckResult(name=name, passed=False, message="Dashboard JSON missing or not an object")

    # Unwrap {"dashboard": {...}} envelope if passed directly
    dash = dashboard.get("dashboard", dashboard) if "panels" not in dashboard and isinstance(dashboard.get("dashboard"), dict) else dashboard

    allowed_uids = set(valid_datasource_uids) if valid_datasource_uids is not None else set(DEFAULT_VALID_DATASOURCE_UIDS)
    issues: list[str] = []

    title = dash.get("title")
    uid = dash.get("uid")
    if not isinstance(title, str) or not title.strip():
        issues.append("missing or empty dashboard 'title'")
    if not isinstance(uid, str) or not uid.strip():
        issues.append("missing or empty dashboard 'uid'")
    elif expected_uid and uid != expected_uid:
        issues.append(f"expected uid '{expected_uid}', got '{uid}'")

    panels = dash.get("panels")
    if not isinstance(panels, list) or len(panels) < min_panels:
        count = len(panels) if isinstance(panels, list) else 0
        issues.append(f"expected at least {min_panels} panel(s), got {count}")
        return CheckResult(name=name, passed=False, message="; ".join(issues))

    seen_ids: set[Any] = set()
    all_exprs: list[str] = []
    used_ds_uids: set[str] = set()
    non_row_panels = [p for p in panels if isinstance(p, dict) and p.get("type") != "row"]
    if len(non_row_panels) < min_panels:
        issues.append(f"expected at least {min_panels} non-row panel(s), got {len(non_row_panels)}")

    for idx, panel in enumerate(non_row_panels):
        pid = panel.get("id", f"index-{idx}")
        label = panel.get("title") or f"panel {pid}"
        if pid in seen_ids:
            issues.append(f"duplicate panel id {pid!r}")
        seen_ids.add(pid)

        # gridPos validation
        gp = panel.get("gridPos")
        if not isinstance(gp, dict) or not all(isinstance(gp.get(k), (int, float)) for k in ("x", "y", "w", "h")):
            issues.append(f"{label}: missing/invalid gridPos")
        else:
            x, y, w, h = gp["x"], gp["y"], gp["w"], gp["h"]
            if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > 24:
                issues.append(f"{label}: gridPos out of 24-column bounds ({gp})")

        # Datasource check
        panel_ds_uid = _extract_ds_uid(panel.get("datasource"))
        panel_ds_type = _extract_ds_type(panel.get("datasource"), panel_ds_uid)
        if panel_ds_uid:
            used_ds_uids.add(panel_ds_uid)
            if allowed_uids and panel_ds_uid not in allowed_uids:
                issues.append(f"{label}: invalid datasource uid '{panel_ds_uid}'")

        # Targets check
        targets = panel.get("targets")
        if not isinstance(targets, list) or not targets:
            issues.append(f"{label}: missing targets")
        else:
            for tidx, tgt in enumerate(targets):
                if not isinstance(tgt, dict):
                    issues.append(f"{label} target[{tidx}]: not an object")
                    continue
                t_ds_uid = _extract_ds_uid(tgt.get("datasource")) or panel_ds_uid
                t_ds_type = _extract_ds_type(tgt.get("datasource"), t_ds_uid) or panel_ds_type
                if not t_ds_uid:
                    issues.append(f"{label} target[{tidx}]: missing datasource uid")
                else:
                    used_ds_uids.add(t_ds_uid)
                    if allowed_uids and t_ds_uid not in allowed_uids:
                        issues.append(f"{label} target[{tidx}]: invalid datasource uid '{t_ds_uid}'")

                expr = tgt.get("expr") if "expr" in tgt else tgt.get("query")
                if not isinstance(expr, str) or not expr.strip():
                    issues.append(f"{label} target[{tidx}]: empty query expr")
                    continue
                all_exprs.append(expr)

                if validate_queries:
                    if t_ds_type == "prometheus":
                        vr = validate_promql_syntax(expr, name=f"{label}_promql")
                        if not vr.passed:
                            issues.append(f"{label} target[{tidx}]: {vr.message}")
                    elif t_ds_type == "loki":
                        vr = validate_logql_syntax(expr, name=f"{label}_logql")
                        if not vr.passed:
                            issues.append(f"{label} target[{tidx}]: {vr.message}")
                    elif t_ds_type == "tempo":
                        vr = validate_traceql_syntax(expr, name=f"{label}_traceql")
                        if not vr.passed:
                            issues.append(f"{label} target[{tidx}]: {vr.message}")

        # Units and thresholds
        fc = panel.get("fieldConfig") if isinstance(panel.get("fieldConfig"), dict) else {}
        defaults = fc.get("defaults") if isinstance(fc.get("defaults"), dict) else {}
        if require_units:
            unit = defaults.get("unit")
            if not isinstance(unit, str) or not unit.strip():
                issues.append(f"{label}: missing fieldConfig.defaults.unit")
        if require_thresholds:
            th = defaults.get("thresholds")
            steps = th.get("steps") if isinstance(th, dict) else None
            if not isinstance(steps, list) or len(steps) < 2:
                issues.append(f"{label}: missing fieldConfig.defaults.thresholds.steps (>=2 steps)")

    if require_no_overlaps:
        overlaps = find_grid_overlaps(non_row_panels)
        for a, b in overlaps:
            issues.append(f"overlapping panels: {a} and {b}")

    joined_exprs = "\n".join(all_exprs)
    for req in required_expr_substrings:
        if req not in joined_exprs:
            issues.append(f"dashboard queries missing required substring '{req}'")
    for forb in forbidden_expr_substrings:
        if forb in joined_exprs:
            issues.append(f"dashboard queries still contain forbidden substring '{forb}'")
    for ds_uid in required_datasource_uids:
        if ds_uid not in used_ds_uids:
            issues.append(f"dashboard missing required datasource '{ds_uid}'")

    if issues:
        return CheckResult(
            name=name,
            passed=False,
            message="; ".join(issues),
            details={"uid": uid, "panel_count": len(non_row_panels), "issues": issues},
        )
    return CheckResult(
        name=name,
        passed=True,
        message=f"Dashboard '{uid}' passed all deterministic checks ({len(non_row_panels)} panels)",
        details={"uid": uid, "panel_count": len(non_row_panels), "datasources": sorted(used_ds_uids)},
    )
