## Benchmark Report: W15B: Neutrino-2 (+v9-rft-dpo s=0.35)

- **Model**: `neutrino-2`
- **Base URL**: `http://127.0.0.1:8000/v1`
- **Tasks**: 24 (k=1, max_steps=8)
- **Pass@1**: 70.8% (17/24)
- **Pass^1**: 70.8%
- **Tool-Error Recovery**: 80.0% (12/15)
- **Avg Latency / Attempt**: 21.97s
- **Avg Steps / Attempt**: 4.92
- **Tokens/sec**: 27.5

| Category | Tasks | Pass@1 | Pass^k | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: |
| `promql` | 4 | 75.0% | 75.0% | 19.07 |
| `logql` | 4 | 75.0% | 75.0% | 13.69 |
| `traceql` | 4 | 100.0% | 100.0% | 14.05 |
| `dashboards` | 4 | 25.0% | 25.0% | 27.79 |
| `incident_rca` | 4 | 50.0% | 50.0% | 38.03 |
| `error_recovery` | 4 | 100.0% | 100.0% | 19.20 |

### Failed Attempts

- `eval-promql-03` (attempt 1): promql_p99_latency: No query_prometheus call passed all checks. Last failure: missing required function/aggregator 'histogram_quantile'; missing required function/aggregator 'rate'; missing grouping label 'le' in by/without clause; Expected ~2.45 (rel_tol=0.05, abs_tol=0.1), got [452.0]; answer_p99: Final answer missing expected value ~2.45 (parsed: [])
- `eval-logql-03` (attempt 1): answer_gw_error_count: Final answer missing expected value ~4.0 (parsed: [5.0, 5.0, 5.0, 3.0, 503.0, 500.0, 503.0, 1.0, 504.0, 1.0, 2.0, 1.0])
- `eval-dash-02` (attempt 1): dashboard_payments_slo_fixed: Payments DB Pool In Use: gridPos out of 24-column bounds ({'x': 14, 'y': 0, 'w': 12, 'h': 8})
- `eval-dash-03` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_checkout_latency_authored: Dashboard JSON missing or not an object
- `eval-dash-04` (attempt 1): dashboard_inventory_health_authored: Inventory stock reserve failures: missing/invalid gridPos; Inventory stock reserve failures target[0]: missing datasource uid; Inventory logs: missing/invalid gridPos; Inventory logs target[0]: missing datasource uid; Inventory logs target[0]: empty query expr; dashboard missing required datasource 'prom-prod-main'; dashboard missing required datasource 'loki-prod-main'
- `eval-rca-02` (attempt 1): answer_rca2_facts: Answer missing required fact(s): ['PaymentsDBPoolExhausted', 'payments-db', 'primary', 'stripe']; answer_rca2_wait_ms: Final answer missing expected value ~2410.0 (parsed: [])
- `eval-rca-03` (attempt 1): answer_rules_out_inventory: Answer missing any of: ['no', 'not']; answer_real_culprits: Answer missing required fact(s): ['checkout', 'payments']; answer_inventory_metric: Final answer missing expected value ~1.0 (parsed: [])
