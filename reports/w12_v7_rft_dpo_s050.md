## Benchmark Report: W12: Neutrino-2 (+v7-rft-dpo s=0.50)

- **Model**: `neutrino-2`
- **Base URL**: `http://127.0.0.1:8000/v1`
- **Tasks**: 24 (k=1, max_steps=8)
- **Pass@1**: 70.8% (17/24)
- **Pass^1**: 70.8%
- **Tool-Error Recovery**: 52.0% (13/25)
- **Avg Latency / Attempt**: 23.31s
- **Avg Steps / Attempt**: 4.92
- **Tokens/sec**: 30.3

| Category | Tasks | Pass@1 | Pass^k | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: |
| `promql` | 4 | 75.0% | 75.0% | 20.90 |
| `logql` | 4 | 75.0% | 75.0% | 13.45 |
| `traceql` | 4 | 100.0% | 100.0% | 17.09 |
| `dashboards` | 4 | 25.0% | 25.0% | 26.28 |
| `incident_rca` | 4 | 50.0% | 50.0% | 43.93 |
| `error_recovery` | 4 | 100.0% | 100.0% | 18.19 |

### Failed Attempts

- `eval-promql-03` (attempt 1): promql_p99_latency: No query_prometheus call passed all checks. Last failure: missing required function/aggregator 'histogram_quantile'; missing grouping label 'le' in by/without clause; Expected ~2.45 (rel_tol=0.05, abs_tol=0.1), got [452.0]; answer_p99: Final answer missing expected value ~2.45 (parsed: [])
- `eval-logql-03` (attempt 1): answer_gw_error_count: Final answer missing expected value ~4.0 (parsed: [5.0, 5.0, 3.0, 503.0, 500.0, 503.0, 1.0, 504.0, 1.0, 2.0, 1.0, 1.0])
- `eval-dash-02` (attempt 1): dashboard_payments_slo_fixed: Payments DB Pool In Use: gridPos out of 24-column bounds ({'x': 14, 'y': 0, 'w': 12, 'h': 8})
- `eval-dash-03` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_checkout_latency_authored: Dashboard JSON missing or not an object
- `eval-dash-04` (attempt 1): dashboard_inventory_health_authored: Inventory Stock Reserve Failures: missing/invalid gridPos; Inventory Logs: missing/invalid gridPos; Inventory Logs target[0]: empty query expr
- `eval-rca-01` (attempt 1): rca_used_metrics: Tool 'query_prometheus' was never called; rca_used_logs: Tool 'query_loki_logs' never succeeded (all calls errored); answer_rca_entities: Answer missing required fact(s): ['checkout-7d9f8c-a1b2', 'OOMKilled', 'payments']; answer_rca_pool: Final answer missing expected value ~100.0 (parsed: [])
- `eval-rca-02` (attempt 1): answer_rca2_wait_ms: Final answer missing expected value ~2410.0 (parsed: [0.9, 1.0, 100.0, 100.0, 100.0, 100.0, 100.0, 5.0, 14.0, 35.0, 504.0, 2.0])
