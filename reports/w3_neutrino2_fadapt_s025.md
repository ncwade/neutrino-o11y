## Benchmark Report: W3: Neutrino-2 (+fadapt s=0.25)

- **Model**: `neutrino-2`
- **Base URL**: `http://127.0.0.1:8000/v1`
- **Tasks**: 24 (k=1, max_steps=8)
- **Pass@1**: 79.2% (19/24)
- **Pass^1**: 79.2%
- **Tool-Error Recovery**: 100.0% (14/14)
- **Avg Latency / Attempt**: 21.92s
- **Avg Steps / Attempt**: 5.04
- **Tokens/sec**: 29.3

| Category | Tasks | Pass@1 | Pass^k | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: |
| `promql` | 4 | 75.0% | 75.0% | 18.72 |
| `logql` | 4 | 75.0% | 75.0% | 16.30 |
| `traceql` | 4 | 100.0% | 100.0% | 15.39 |
| `dashboards` | 4 | 50.0% | 50.0% | 26.81 |
| `incident_rca` | 4 | 75.0% | 75.0% | 36.39 |
| `error_recovery` | 4 | 100.0% | 100.0% | 17.90 |

### Failed Attempts

- `eval-promql-03` (attempt 1): promql_p99_latency: No query_prometheus call passed all checks. Last failure: missing grouping label 'le' in by/without clause; No numeric samples returned (expected 2.45); answer_p99: Final answer missing expected value ~2.45 (parsed: [])
- `eval-logql-03` (attempt 1): answer_gw_error_count: Final answer missing expected value ~4.0 (parsed: [5.0, 5.0, 5.0, 3.0, 503.0, 500.0, 503.0, 1.0, 1.0, 1.0, 1.0, 504.0])
- `eval-dash-03` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_checkout_latency_authored: Dashboard JSON missing or not an object
- `eval-dash-04` (attempt 1): dashboard_inventory_health_authored: Inventory stock reserve failures: missing/invalid gridPos; Inventory logs (service=inventory): missing/invalid gridPos; Inventory logs (service=inventory) target[0]: empty query expr
- `eval-rca-03` (attempt 1): answer_rules_out_inventory: Answer missing any of: ['no', 'not']; answer_real_culprits: Answer missing required fact(s): ['checkout', 'payments']; answer_inventory_metric: Final answer missing expected value ~1.0 (parsed: [])
