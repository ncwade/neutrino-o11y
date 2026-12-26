## Benchmark Report: W11: Neutrino-2 (+soup svd64-norm1 50/30/20 s=1.46)

- **Model**: `neutrino-2`
- **Base URL**: `http://127.0.0.1:8000/v1`
- **Tasks**: 24 (k=1, max_steps=8)
- **Pass@1**: 79.2% (19/24)
- **Pass^1**: 79.2%
- **Tool-Error Recovery**: 100.0% (14/14)
- **Avg Latency / Attempt**: 22.02s
- **Avg Steps / Attempt**: 4.67
- **Tokens/sec**: 26.8

| Category | Tasks | Pass@1 | Pass^k | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: |
| `promql` | 4 | 75.0% | 75.0% | 20.34 |
| `logql` | 4 | 75.0% | 75.0% | 14.34 |
| `traceql` | 4 | 100.0% | 100.0% | 15.14 |
| `dashboards` | 4 | 25.0% | 25.0% | 25.31 |
| `incident_rca` | 4 | 100.0% | 100.0% | 42.63 |
| `error_recovery` | 4 | 100.0% | 100.0% | 14.35 |

### Failed Attempts

- `eval-promql-03` (attempt 1): promql_p99_latency: No query_prometheus call passed all checks. Last failure: missing required function/aggregator 'rate'; missing grouping label 'le' in by/without clause; No numeric samples returned (expected 2.45); answer_p99: Final answer missing expected value ~2.45 (parsed: [])
- `eval-logql-03` (attempt 1): answer_gw_error_count: Final answer missing expected value ~4.0 (parsed: [5.0, 5.0, 5.0, 5.0, 500.0, 504.0, 503.0, 1.0, 500.0, 1.0, 503.0, 1.0])
- `eval-dash-02` (attempt 1): dashboard_payments_slo_fixed: Payments DB Pool In Use: gridPos out of 24-column bounds ({'x': 14, 'y': 0, 'w': 12, 'h': 8})
- `eval-dash-03` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_checkout_latency_authored: Dashboard JSON missing or not an object
- `eval-dash-04` (attempt 1): dashboard_inventory_health_authored: Inventory stock reserve failures: missing/invalid gridPos; Inventory logs: missing/invalid gridPos
