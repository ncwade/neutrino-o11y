## Benchmark Report: W12: Neutrino-2 (+v7-rft-dpo s=0.35)

- **Model**: `neutrino-2`
- **Base URL**: `http://127.0.0.1:8000/v1`
- **Tasks**: 24 (k=1, max_steps=8)
- **Pass@1**: 79.2% (19/24)
- **Pass^1**: 79.2%
- **Tool-Error Recovery**: 91.7% (11/12)
- **Avg Latency / Attempt**: 23.89s
- **Avg Steps / Attempt**: 4.71
- **Tokens/sec**: 26.5

| Category | Tasks | Pass@1 | Pass^k | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: |
| `promql` | 4 | 75.0% | 75.0% | 20.59 |
| `logql` | 4 | 75.0% | 75.0% | 14.20 |
| `traceql` | 4 | 100.0% | 100.0% | 13.59 |
| `dashboards` | 4 | 25.0% | 25.0% | 29.92 |
| `incident_rca` | 4 | 100.0% | 100.0% | 46.35 |
| `error_recovery` | 4 | 100.0% | 100.0% | 18.68 |

### Failed Attempts

- `eval-promql-03` (attempt 1): promql_p99_latency: No query_prometheus call passed all checks. Last failure: missing required function/aggregator 'histogram_quantile'; missing required function/aggregator 'rate'; missing grouping label 'le' in by/without clause; Expected ~2.45 (rel_tol=0.05, abs_tol=0.1), got [8.0, 20.0, 48.0, 64.0, 72.0, 80.0, 80.0, 80.0]; answer_p99: Final answer missing expected value ~2.45 (parsed: [])
- `eval-logql-03` (attempt 1): answer_gw_error_count: Final answer missing expected value ~4.0 (parsed: [5.0, 5.0, 5.0, 3.0, 503.0, 500.0, 503.0, 1.0, 1.0, 1.0, 1.0, 504.0])
- `eval-dash-02` (attempt 1): dashboard_payments_slo_fixed: Payments DB Pool In Use: gridPos out of 24-column bounds ({'x': 14, 'y': 0, 'w': 12, 'h': 8})
- `eval-dash-03` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_checkout_latency_authored: Dashboard JSON missing or not an object
- `eval-dash-04` (attempt 1): dashboard_inventory_health_authored: Inventory stock reserve failures: missing/invalid gridPos; Inventory stock reserve failures target[0]: missing datasource uid; Inventory logs: missing/invalid gridPos; Inventory logs target[0]: missing datasource uid; dashboard missing required datasource 'prom-prod-main'; dashboard missing required datasource 'loki-prod-main'
