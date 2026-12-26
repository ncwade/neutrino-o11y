## Benchmark Report: W10: Neutrino-2 (+soup concat r=208 50/30/20)

- **Model**: `neutrino-2`
- **Base URL**: `http://127.0.0.1:8000/v1`
- **Tasks**: 24 (k=1, max_steps=8)
- **Pass@1**: 79.2% (19/24)
- **Pass^1**: 79.2%
- **Tool-Error Recovery**: 100.0% (9/9)
- **Avg Latency / Attempt**: 32.67s
- **Avg Steps / Attempt**: 4.58
- **Tokens/sec**: 17.4

| Category | Tasks | Pass@1 | Pass^k | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: |
| `promql` | 4 | 75.0% | 75.0% | 32.18 |
| `logql` | 4 | 75.0% | 75.0% | 24.52 |
| `traceql` | 4 | 100.0% | 100.0% | 23.54 |
| `dashboards` | 4 | 50.0% | 50.0% | 36.51 |
| `incident_rca` | 4 | 75.0% | 75.0% | 55.43 |
| `error_recovery` | 4 | 100.0% | 100.0% | 23.83 |

### Failed Attempts

- `eval-promql-03` (attempt 1): promql_p99_latency: No query_prometheus call passed all checks. Last failure: missing required function/aggregator 'histogram_quantile'; missing grouping label 'le' in by/without clause; Expected ~2.45 (rel_tol=0.05, abs_tol=0.1), got [452.0]; answer_p99: Final answer missing expected value ~2.45 (parsed: [])
- `eval-logql-03` (attempt 1): answer_gw_error_count: Final answer missing expected value ~4.0 (parsed: [5.0, 5.0, 5.0, 500.0, 504.0])
- `eval-dash-03` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_checkout_latency_authored: Dashboard JSON missing or not an object
- `eval-dash-04` (attempt 1): dashboard_inventory_health_authored: Inventory stock reserve failures: missing/invalid gridPos; Inventory logs: missing/invalid gridPos
- `eval-rca-01` (attempt 1): answer_rca_entities: Answer missing required fact(s): ['checkout-7d9f8c-a1b2', 'OOMKilled', 'payments']; answer_rca_pool: Final answer missing expected value ~100.0 (parsed: [])
