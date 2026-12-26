## Benchmark Report: W8: Neutrino-2 (+v4-r128 s=0.50)

- **Model**: `neutrino-2`
- **Base URL**: `http://127.0.0.1:8000/v1`
- **Tasks**: 24 (k=1, max_steps=8)
- **Pass@1**: 83.3% (20/24)
- **Pass^1**: 83.3%
- **Tool-Error Recovery**: 100.0% (9/9)
- **Avg Latency / Attempt**: 23.20s
- **Avg Steps / Attempt**: 4.33
- **Tokens/sec**: 24.7

| Category | Tasks | Pass@1 | Pass^k | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: |
| `promql` | 4 | 75.0% | 75.0% | 22.71 |
| `logql` | 4 | 75.0% | 75.0% | 14.37 |
| `traceql` | 4 | 100.0% | 100.0% | 16.52 |
| `dashboards` | 4 | 50.0% | 50.0% | 28.24 |
| `incident_rca` | 4 | 100.0% | 100.0% | 42.76 |
| `error_recovery` | 4 | 100.0% | 100.0% | 14.61 |

### Failed Attempts

- `eval-promql-03` (attempt 1): promql_p99_latency: No query_prometheus call passed all checks. Last failure: missing grouping label 'le' in by/without clause; No numeric samples returned (expected 2.45); answer_p99: Final answer missing expected value ~2.45 (parsed: [])
- `eval-logql-03` (attempt 1): answer_gw_error_count: Final answer missing expected value ~4.0 (parsed: [5.0, 5.0, 2026.0, 12.0, 20.0, 35.0, 20.0, 503.0, 500.0, 504.0])
- `eval-dash-03` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_checkout_latency_authored: Dashboard JSON missing or not an object
- `eval-dash-04` (attempt 1): dashboard_inventory_health_authored: Inventory stock reserve failures: missing/invalid gridPos; Inventory stock reserve failures target[0]: missing datasource uid; Inventory stock reserve failures target[0]: empty query expr; Inventory logs: missing/invalid gridPos; Inventory logs target[0]: missing datasource uid; dashboard missing required datasource 'prom-prod-main'; dashboard missing required datasource 'loki-prod-main'
