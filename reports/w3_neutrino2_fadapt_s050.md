## Benchmark Report: W3: Neutrino-2 (+fadapt s=0.50)

- **Model**: `neutrino-2`
- **Base URL**: `http://127.0.0.1:8000/v1`
- **Tasks**: 24 (k=1, max_steps=8)
- **Pass@1**: 83.3% (20/24)
- **Pass^1**: 83.3%
- **Tool-Error Recovery**: 100.0% (10/10)
- **Avg Latency / Attempt**: 21.26s
- **Avg Steps / Attempt**: 5.12
- **Tokens/sec**: 29.6

| Category | Tasks | Pass@1 | Pass^k | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: |
| `promql` | 4 | 75.0% | 75.0% | 20.17 |
| `logql` | 4 | 100.0% | 100.0% | 17.77 |
| `traceql` | 4 | 100.0% | 100.0% | 14.41 |
| `dashboards` | 4 | 50.0% | 50.0% | 27.66 |
| `incident_rca` | 4 | 75.0% | 75.0% | 33.16 |
| `error_recovery` | 4 | 100.0% | 100.0% | 14.38 |

### Failed Attempts

- `eval-promql-03` (attempt 1): promql_p99_latency: No query_prometheus call passed all checks. Last failure: missing required function/aggregator 'histogram_quantile'; missing grouping label 'le' in by/without clause; Expected ~2.45 (rel_tol=0.05, abs_tol=0.1), got [452.0]; answer_p99: Final answer missing expected value ~2.45 (parsed: [])
- `eval-dash-03` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_checkout_latency_authored: Dashboard JSON missing or not an object
- `eval-dash-04` (attempt 1): dashboard_inventory_health_authored: Inventory stock reserve failures: missing/invalid gridPos; Inventory logs (service=inventory): missing/invalid gridPos; Inventory logs (service=inventory) target[0]: empty query expr
- `eval-rca-03` (attempt 1): rca3_used_logs: Tool 'query_loki_logs' was never called; answer_rules_out_inventory: Answer missing any of: ['no', 'not']; answer_real_culprits: Answer missing required fact(s): ['checkout', 'payments']; answer_inventory_metric: Final answer missing expected value ~1.0 (parsed: [])
