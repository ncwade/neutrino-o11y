"""Deterministic HTTP API verifiers against a live Grafana/Prometheus/Loki/Tempo stack.

Mirrors grafana/o11y-bench deterministic checks (DashboardFact / GrafanaApiFact)
so the same grading primitives can run against either the offline mock engine or
a live Docker observability stack.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import httpx

from neutrino_o11y.grading.dashboard_checks import check_dashboard
from neutrino_o11y.grading.schema import CheckResult


@dataclass
class LiveStackConfig:
    """Connection configuration for a live Grafana/LGTM stack."""

    grafana_url: str = "http://127.0.0.1:3000"
    prometheus_url: str = "http://127.0.0.1:9090"
    loki_url: str = "http://127.0.0.1:3100"
    tempo_url: str = "http://127.0.0.1:3200"
    grafana_token: str | None = None
    grafana_basic_auth: tuple[str, str] | None = ("admin", "admin")
    timeout_s: float = 15.0

    def grafana_headers(self) -> dict[str, str]:
        if self.grafana_token:
            return {"Authorization": f"Bearer {self.grafana_token}"}
        return {}


@dataclass
class DashboardFact:
    """Deterministic assertion against a saved Grafana dashboard fetched via HTTP API."""

    uid: str
    name: str = "dashboard_fact"
    min_panels: int = 1
    valid_datasource_uids: Sequence[str] | None = None
    require_units: bool = False
    require_thresholds: bool = False
    require_no_overlaps: bool = True
    required_expr_substrings: Sequence[str] = ()
    forbidden_expr_substrings: Sequence[str] = ()
    required_datasource_uids: Sequence[str] = ()


@dataclass
class GrafanaApiFact:
    """Deterministic assertion against any Grafana HTTP API endpoint."""

    path: str
    name: str = "grafana_api_fact"
    method: str = "GET"
    expected_status: int = 200
    expected_json_keys: Sequence[str] = ()
    expected_substrings: Sequence[str] = ()
    min_list_length: int | None = None
    predicate_label: str = ""
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class PrometheusQueryFact:
    """Deterministic assertion against live Prometheus /api/v1/query."""

    query: str
    name: str = "prometheus_fact"
    expected_value: float | None = None
    rel_tol: float = 0.05
    abs_tol: float = 0.01
    min_results: int = 1


@dataclass
class LokiQueryFact:
    """Deterministic assertion against live Loki /loki/api/v1/query_range."""

    query: str
    name: str = "loki_fact"
    min_streams: int = 1
    required_substrings: Sequence[str] = ()
    limit: int = 50


@dataclass
class TempoTraceFact:
    """Deterministic assertion against live Tempo /api/search."""

    query: str
    name: str = "tempo_fact"
    min_traces: int = 1
    required_services: Sequence[str] = ()


def _make_client(config: LiveStackConfig, client: httpx.Client | None) -> tuple[httpx.Client, bool]:
    if client is not None:
        return client, False
    return httpx.Client(timeout=config.timeout_s), True


def verify_live_stack_health(
    config: LiveStackConfig,
    client: httpx.Client | None = None,
) -> CheckResult:
    """Check health endpoints across Grafana, Prometheus, Loki, and Tempo."""
    c, owned = _make_client(config, client)
    checks: dict[str, Any] = {}
    failed: list[str] = []
    targets = {
        "grafana": f"{config.grafana_url.rstrip('/')}/api/health",
        "prometheus": f"{config.prometheus_url.rstrip('/')}/-/healthy",
        "loki": f"{config.loki_url.rstrip('/')}/ready",
        "tempo": f"{config.tempo_url.rstrip('/')}/ready",
    }
    try:
        for svc, url in targets.items():
            try:
                resp = c.get(url)
                checks[svc] = resp.status_code
                if resp.status_code >= 400:
                    failed.append(f"{svc}={resp.status_code}")
            except Exception as exc:
                checks[svc] = str(exc)
                failed.append(f"{svc}=error")
    finally:
        if owned:
            c.close()

    if failed:
        return CheckResult(
            name="live_stack_health",
            passed=False,
            message=f"Unhealthy stack components: {', '.join(failed)}",
            details=checks,
        )
    return CheckResult(
        name="live_stack_health",
        passed=True,
        message="All LGTM stack components healthy",
        details=checks,
    )


def verify_dashboard_fact(
    config: LiveStackConfig,
    fact: DashboardFact,
    client: httpx.Client | None = None,
) -> CheckResult:
    """Fetch a dashboard from Grafana API and validate it deterministically."""
    c, owned = _make_client(config, client)
    url = f"{config.grafana_url.rstrip('/')}/api/dashboards/uid/{fact.uid}"
    try:
        resp = c.get(
            url,
            headers=config.grafana_headers(),
            auth=None if config.grafana_token else config.grafana_basic_auth,
        )
    except Exception as exc:
        return CheckResult(name=fact.name, passed=False, message=f"HTTP error fetching {url}: {exc}")
    finally:
        if owned:
            c.close()

    if resp.status_code != 200:
        return CheckResult(
            name=fact.name,
            passed=False,
            message=f"Dashboard '{fact.uid}' returned HTTP {resp.status_code}",
            details={"url": url, "status_code": resp.status_code},
        )
    payload = resp.json()
    dash = payload.get("dashboard", payload)
    return check_dashboard(
        dash,
        valid_datasource_uids=fact.valid_datasource_uids,
        expected_uid=fact.uid,
        min_panels=fact.min_panels,
        require_units=fact.require_units,
        require_thresholds=fact.require_thresholds,
        require_no_overlaps=fact.require_no_overlaps,
        required_expr_substrings=fact.required_expr_substrings,
        forbidden_expr_substrings=fact.forbidden_expr_substrings,
        required_datasource_uids=fact.required_datasource_uids,
        name=fact.name,
    )


def verify_grafana_api_fact(
    config: LiveStackConfig,
    fact: GrafanaApiFact,
    client: httpx.Client | None = None,
) -> CheckResult:
    """Execute a deterministic assertion against a Grafana HTTP API endpoint."""
    c, owned = _make_client(config, client)
    url = f"{config.grafana_url.rstrip('/')}/{fact.path.lstrip('/')}"
    try:
        resp = c.request(
            fact.method,
            url,
            params=fact.params or None,
            headers=config.grafana_headers(),
            auth=None if config.grafana_token else config.grafana_basic_auth,
        )
    except Exception as exc:
        return CheckResult(name=fact.name, passed=False, message=f"HTTP error calling {url}: {exc}")
    finally:
        if owned:
            c.close()

    if resp.status_code != fact.expected_status:
        return CheckResult(
            name=fact.name,
            passed=False,
            message=f"Expected HTTP {fact.expected_status}, got {resp.status_code}",
            details={"url": url},
        )

    issues: list[str] = []
    text = resp.text
    for needle in fact.expected_substrings:
        if needle not in text:
            issues.append(f"response missing substring '{needle}'")

    if fact.expected_json_keys or fact.min_list_length is not None:
        try:
            body = resp.json()
        except Exception as exc:
            return CheckResult(name=fact.name, passed=False, message=f"Invalid JSON response: {exc}")
        if fact.min_list_length is not None:
            if not isinstance(body, list) or len(body) < fact.min_list_length:
                actual = len(body) if isinstance(body, list) else type(body).__name__
                issues.append(f"expected list len >= {fact.min_list_length}, got {actual}")
        if fact.expected_json_keys:
            if isinstance(body, dict):
                for key in fact.expected_json_keys:
                    if key not in body:
                        issues.append(f"missing JSON key '{key}'")
            else:
                issues.append("expected JSON object for expected_json_keys check")

    if issues:
        return CheckResult(name=fact.name, passed=False, message="; ".join(issues), details={"url": url})
    return CheckResult(name=fact.name, passed=True, message=f"Grafana API fact satisfied ({fact.path})")


def verify_prometheus_fact(
    config: LiveStackConfig,
    fact: PrometheusQueryFact,
    client: httpx.Client | None = None,
) -> CheckResult:
    """Query live Prometheus and check result count / optional numeric value."""
    c, owned = _make_client(config, client)
    url = f"{config.prometheus_url.rstrip('/')}/api/v1/query"
    try:
        resp = c.get(url, params={"query": fact.query})
    except Exception as exc:
        return CheckResult(name=fact.name, passed=False, message=f"Prometheus request error: {exc}")
    finally:
        if owned:
            c.close()

    if resp.status_code != 200:
        return CheckResult(name=fact.name, passed=False, message=f"Prometheus HTTP {resp.status_code}: {resp.text[:200]}")
    body = resp.json()
    if body.get("status") != "success":
        return CheckResult(name=fact.name, passed=False, message=f"Prometheus error: {body.get('error')}")
    results = body.get("data", {}).get("result", [])
    if len(results) < fact.min_results:
        return CheckResult(
            name=fact.name,
            passed=False,
            message=f"Expected >= {fact.min_results} series, got {len(results)}",
        )
    if fact.expected_value is not None:
        vals: list[float] = []
        for item in results:
            try:
                vals.append(float(item["value"][1]))
            except (KeyError, IndexError, TypeError, ValueError):
                pass
        if not any(math.isclose(v, fact.expected_value, rel_tol=fact.rel_tol, abs_tol=fact.abs_tol) for v in vals):
            return CheckResult(
                name=fact.name,
                passed=False,
                message=f"Expected ~{fact.expected_value}, got {vals}",
            )
    return CheckResult(name=fact.name, passed=True, message=f"Prometheus query returned {len(results)} series")


def verify_loki_fact(
    config: LiveStackConfig,
    fact: LokiQueryFact,
    client: httpx.Client | None = None,
) -> CheckResult:
    """Query live Loki and assert stream count and required substrings."""
    c, owned = _make_client(config, client)
    url = f"{config.loki_url.rstrip('/')}/loki/api/v1/query_range"
    try:
        resp = c.get(url, params={"query": fact.query, "limit": fact.limit})
    except Exception as exc:
        return CheckResult(name=fact.name, passed=False, message=f"Loki request error: {exc}")
    finally:
        if owned:
            c.close()

    if resp.status_code != 200:
        return CheckResult(name=fact.name, passed=False, message=f"Loki HTTP {resp.status_code}: {resp.text[:200]}")
    body = resp.json()
    results = body.get("data", {}).get("result", [])
    if len(results) < fact.min_streams:
        return CheckResult(name=fact.name, passed=False, message=f"Expected >= {fact.min_streams} stream(s), got {len(results)}")
    raw_text = resp.text
    missing = [s for s in fact.required_substrings if s not in raw_text]
    if missing:
        return CheckResult(name=fact.name, passed=False, message=f"Loki results missing substrings: {missing}")
    return CheckResult(name=fact.name, passed=True, message=f"Loki query returned {len(results)} stream(s)")


def verify_tempo_fact(
    config: LiveStackConfig,
    fact: TempoTraceFact,
    client: httpx.Client | None = None,
) -> CheckResult:
    """Query live Tempo /api/search and assert matching traces."""
    c, owned = _make_client(config, client)
    url = f"{config.tempo_url.rstrip('/')}/api/search"
    try:
        resp = c.get(url, params={"q": fact.query})
    except Exception as exc:
        return CheckResult(name=fact.name, passed=False, message=f"Tempo request error: {exc}")
    finally:
        if owned:
            c.close()

    if resp.status_code != 200:
        return CheckResult(name=fact.name, passed=False, message=f"Tempo HTTP {resp.status_code}: {resp.text[:200]}")
    body = resp.json()
    traces = body.get("traces", [])
    if len(traces) < fact.min_traces:
        return CheckResult(name=fact.name, passed=False, message=f"Expected >= {fact.min_traces} trace(s), got {len(traces)}")
    root_services = {t.get("rootServiceName") for t in traces if isinstance(t, dict)}
    missing = [s for s in fact.required_services if s not in root_services]
    if missing:
        return CheckResult(name=fact.name, passed=False, message=f"Tempo results missing services: {missing}")
    return CheckResult(name=fact.name, passed=True, message=f"Tempo search returned {len(traces)} trace(s)")


def run_live_checks(
    config: LiveStackConfig,
    facts: Sequence[DashboardFact | GrafanaApiFact | PrometheusQueryFact | LokiQueryFact | TempoTraceFact],
    client: httpx.Client | None = None,
) -> list[CheckResult]:
    """Execute a heterogeneous batch of deterministic live-stack checks."""
    c, owned = _make_client(config, client)
    out: list[CheckResult] = []
    try:
        for fact in facts:
            if isinstance(fact, DashboardFact):
                out.append(verify_dashboard_fact(config, fact, client=c))
            elif isinstance(fact, GrafanaApiFact):
                out.append(verify_grafana_api_fact(config, fact, client=c))
            elif isinstance(fact, PrometheusQueryFact):
                out.append(verify_prometheus_fact(config, fact, client=c))
            elif isinstance(fact, LokiQueryFact):
                out.append(verify_loki_fact(config, fact, client=c))
            elif isinstance(fact, TempoTraceFact):
                out.append(verify_tempo_fact(config, fact, client=c))
    finally:
        if owned:
            c.close()
    return out
