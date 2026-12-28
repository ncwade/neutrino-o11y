## Benchmark Report: W14B: Neutrino-2 (+v8-rft-dpo s=0.25)

- **Model**: `neutrino-2`
- **Base URL**: `http://127.0.0.1:8000/v1`
- **Tasks**: 24 (k=1, max_steps=8)
- **Pass@1**: 75.0% (18/24)
- **Pass^1**: 75.0%
- **Tool-Error Recovery**: 94.1% (16/17)
- **Avg Latency / Attempt**: 23.27s
- **Avg Steps / Attempt**: 4.92
- **Tokens/sec**: 26.9

| Category | Tasks | Pass@1 | Pass^k | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: |
| `promql` | 4 | 75.0% | 75.0% | 18.62 |
| `logql` | 4 | 75.0% | 75.0% | 15.04 |
| `traceql` | 4 | 100.0% | 100.0% | 16.42 |
| `dashboards` | 4 | 50.0% | 50.0% | 32.41 |
| `incident_rca` | 4 | 50.0% | 50.0% | 37.95 |
| `error_recovery` | 4 | 100.0% | 100.0% | 19.18 |

### Failed Attempts

- `eval-promql-03` (attempt 1): promql_p99_latency: No query_prometheus call passed all checks. Last failure: missing required function/aggregator 'histogram_quantile'; missing grouping label 'le' in by/without clause; Expected ~2.45 (rel_tol=0.05, abs_tol=0.1), got [452.0]; answer_p99: Final answer missing expected value ~2.45 (parsed: [])
- `eval-logql-03` (attempt 1): answer_gw_error_count: Final answer missing expected value ~4.0 (parsed: [5.0, 5.0, 3.0, 503.0, 500.0, 503.0, 1.0, 504.0])
- `eval-dash-03` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_checkout_latency_authored: Dashboard JSON missing or not an object
- `eval-dash-04` (attempt 1): dashboard_inventory_health_authored: Inventory Stock Reserve Failures: missing/invalid gridPos; Inventory Stock Reserve Failures target[0]: missing datasource uid; Inventory Logs: missing/invalid gridPos; Inventory Logs target[0]: missing datasource uid; dashboard missing required datasource 'prom-prod-main'; dashboard missing required datasource 'loki-prod-main'
- `eval-rca-02` (attempt 1): answer_rca2_facts: Answer missing required fact(s): ['PaymentsDBPoolExhausted', 'payments-db', 'primary', 'stripe']; answer_rca2_wait_ms: Final answer missing expected value ~2410.0 (parsed: [])
- `eval-rca-03` (attempt 1): answer_rules_out_inventory: Answer missing any of: ['no', 'not']; answer_real_culprits: Answer missing required fact(s): ['checkout', 'payments']; answer_inventory_metric: Final answer missing expected value ~1.0 (parsed: [])
