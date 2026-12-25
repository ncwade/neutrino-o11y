## Benchmark Report: W2-A: Neutrino-2 (raw, 2048)

- **Model**: `neutrino-2`
- **Base URL**: `http://127.0.0.1:8000/v1`
- **Tasks**: 24 (k=1, max_steps=8)
- **Pass@1**: 79.2% (19/24)
- **Pass^1**: 79.2%
- **Tool-Error Recovery**: 93.8% (15/16)
- **Avg Latency / Attempt**: 20.90s
- **Avg Steps / Attempt**: 4.92
- **Tokens/sec**: 29.9

| Category | Tasks | Pass@1 | Pass^k | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: |
| `promql` | 4 | 75.0% | 75.0% | 15.49 |
| `logql` | 4 | 75.0% | 75.0% | 15.19 |
| `traceql` | 4 | 100.0% | 100.0% | 15.45 |
| `dashboards` | 4 | 50.0% | 50.0% | 27.80 |
| `incident_rca` | 4 | 75.0% | 75.0% | 35.93 |
| `error_recovery` | 4 | 100.0% | 100.0% | 15.53 |

### Failed Attempts

- `eval-promql-03` (attempt 1): promql_p99_latency: No query_prometheus call passed all checks. Last failure: missing required function/aggregator 'histogram_quantile'; missing label matcher service=~'checkout'; missing grouping label 'le' in by/without clause; Expected ~2.45 (rel_tol=0.05, abs_tol=0.1), got [452.0]; answer_p99: Final answer missing expected value ~2.45 (parsed: [])
- `eval-logql-03` (attempt 1): answer_gw_error_count: Final answer missing expected value ~4.0 (parsed: [5.0, 5.0, 5.0, 2026.0, 12.0, 20.0, 35.0, 20.0, 3.0, 503.0, 1.0, 500.0])
- `eval-dash-03` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_checkout_latency_authored: Dashboard JSON missing or not an object
- `eval-dash-04` (attempt 1): dashboard_inventory_health_authored: Inventory Stock Reserve Failures: missing/invalid gridPos; Inventory Logs: missing/invalid gridPos
- `eval-rca-03` (attempt 1): rca3_used_logs: Tool 'query_loki_logs' never succeeded (all calls errored); rca3_used_traces: Tool 'search_traces' was never called; answer_rules_out_inventory: Answer missing any of: ['no', 'not']; answer_real_culprits: Answer missing required fact(s): ['checkout', 'payments']; answer_inventory_metric: Final answer missing expected value ~1.0 (parsed: [])
