## Benchmark Report: W15B: Neutrino-2 (+v9-rft-dpo s=0.25)

- **Model**: `neutrino-2`
- **Base URL**: `http://127.0.0.1:8000/v1`
- **Tasks**: 24 (k=1, max_steps=8)
- **Pass@1**: 79.2% (19/24)
- **Pass^1**: 79.2%
- **Tool-Error Recovery**: 100.0% (11/11)
- **Avg Latency / Attempt**: 24.10s
- **Avg Steps / Attempt**: 4.92
- **Tokens/sec**: 26.8

| Category | Tasks | Pass@1 | Pass^k | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: |
| `promql` | 4 | 75.0% | 75.0% | 21.44 |
| `logql` | 4 | 75.0% | 75.0% | 14.73 |
| `traceql` | 4 | 100.0% | 100.0% | 16.46 |
| `dashboards` | 4 | 25.0% | 25.0% | 28.12 |
| `incident_rca` | 4 | 100.0% | 100.0% | 45.15 |
| `error_recovery` | 4 | 100.0% | 100.0% | 18.70 |

### Failed Attempts

- `eval-promql-03` (attempt 1): promql_p99_latency: No query_prometheus call passed all checks. Last failure: missing required function/aggregator 'histogram_quantile'; missing grouping label 'le' in by/without clause; Expected ~2.45 (rel_tol=0.05, abs_tol=0.1), got [452.0]; answer_p99: Final answer missing expected value ~2.45 (parsed: [])
- `eval-logql-03` (attempt 1): answer_gw_error_count: Final answer missing expected value ~4.0 (parsed: [5.0, 5.0, 5.0, 2026.0, 12.0, 20.0, 35.0, 20.0, 3.0, 503.0, 500.0, 503.0])
- `eval-dash-02` (attempt 1): dashboard_payments_slo_fixed: Payments DB Pool In Use: gridPos out of 24-column bounds ({'x': 14, 'y': 0, 'w': 12, 'h': 8})
- `eval-dash-03` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_checkout_latency_authored: Dashboard JSON missing or not an object
- `eval-dash-04` (attempt 1): dashboard_inventory_health_authored: Inventory stock reserve failures: missing/invalid gridPos; Inventory stock reserve failures target[0]: missing datasource uid; Inventory logs: missing/invalid gridPos; Inventory logs target[0]: missing datasource uid; dashboard missing required datasource 'prom-prod-main'; dashboard missing required datasource 'loki-prod-main'
