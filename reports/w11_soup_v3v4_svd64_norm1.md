## Benchmark Report: W11: Neutrino-2 (+soup v3v4-svd64-norm1 60/40 s=1.35)

- **Model**: `neutrino-2`
- **Base URL**: `http://127.0.0.1:8000/v1`
- **Tasks**: 24 (k=1, max_steps=8)
- **Pass@1**: 79.2% (19/24)
- **Pass^1**: 79.2%
- **Tool-Error Recovery**: 85.7% (6/7)
- **Avg Latency / Attempt**: 21.25s
- **Avg Steps / Attempt**: 4.33
- **Tokens/sec**: 25.9

| Category | Tasks | Pass@1 | Pass^k | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: |
| `promql` | 4 | 75.0% | 75.0% | 20.19 |
| `logql` | 4 | 75.0% | 75.0% | 13.08 |
| `traceql` | 4 | 100.0% | 100.0% | 13.00 |
| `dashboards` | 4 | 50.0% | 50.0% | 26.78 |
| `incident_rca` | 4 | 75.0% | 75.0% | 37.20 |
| `error_recovery` | 4 | 100.0% | 100.0% | 17.24 |

### Failed Attempts

- `eval-promql-03` (attempt 1): promql_p99_latency: No query_prometheus call passed all checks. Last failure: missing required function/aggregator 'histogram_quantile'; missing grouping label 'le' in by/without clause; Expected ~2.45 (rel_tol=0.05, abs_tol=0.1), got [452.0]; answer_p99: Final answer missing expected value ~2.45 (parsed: [])
- `eval-logql-03` (attempt 1): answer_gw_error_count: Final answer missing expected value ~4.0 (parsed: [5.0, 5.0, 5.0, 5.0, 3.0, 503.0, 500.0, 503.0, 1.0, 504.0])
- `eval-dash-03` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_checkout_latency_authored: Dashboard JSON missing or not an object
- `eval-dash-04` (attempt 1): dashboard_inventory_health_authored: Inventory stock reserve failures: missing/invalid gridPos; Inventory stock reserve failures target[0]: missing datasource uid; Inventory logs: missing/invalid gridPos; Inventory logs target[0]: missing datasource uid; dashboard missing required datasource 'prom-prod-main'; dashboard missing required datasource 'loki-prod-main'
- `eval-rca-01` (attempt 1): answer_rca_entities: Answer missing required fact(s): ['checkout-7d9f8c-a1b2', 'OOMKilled', 'payments']; answer_rca_pool: Final answer missing expected value ~100.0 (parsed: [])
