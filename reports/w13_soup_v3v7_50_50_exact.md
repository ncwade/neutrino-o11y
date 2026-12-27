## Benchmark Report: W13: Neutrino-2 (+WARP v3v7 50/50 exact r=64)

- **Model**: `neutrino-2`
- **Base URL**: `http://127.0.0.1:8000/v1`
- **Tasks**: 24 (k=1, max_steps=8)
- **Pass@1**: 75.0% (18/24)
- **Pass^1**: 75.0%
- **Tool-Error Recovery**: 78.6% (11/14)
- **Avg Latency / Attempt**: 21.98s
- **Avg Steps / Attempt**: 4.62
- **Tokens/sec**: 26.4

| Category | Tasks | Pass@1 | Pass^k | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: |
| `promql` | 4 | 75.0% | 75.0% | 23.18 |
| `logql` | 4 | 75.0% | 75.0% | 15.20 |
| `traceql` | 4 | 100.0% | 100.0% | 13.81 |
| `dashboards` | 4 | 50.0% | 50.0% | 26.12 |
| `incident_rca` | 4 | 50.0% | 50.0% | 34.34 |
| `error_recovery` | 4 | 100.0% | 100.0% | 19.23 |

### Failed Attempts

- `eval-promql-03` (attempt 1): promql_p99_latency: No query_prometheus call passed all checks. Last failure: missing grouping label 'le' in by/without clause; No numeric samples returned (expected 2.45); answer_p99: Final answer missing expected value ~2.45 (parsed: [])
- `eval-logql-03` (attempt 1): answer_gw_error_count: Final answer missing expected value ~4.0 (parsed: [5.0, 5.0, 3.0, 503.0, 500.0, 503.0, 1.0, 504.0, 200.0, 5.0])
- `eval-dash-03` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_checkout_latency_authored: Dashboard JSON missing or not an object
- `eval-dash-04` (attempt 1): dashboard_inventory_health_authored: Inventory stock reserve failures: missing/invalid gridPos; Inventory logs: missing/invalid gridPos
- `eval-rca-02` (attempt 1): answer_rca2_facts: Answer missing required fact(s): ['PaymentsDBPoolExhausted', 'payments-db', 'primary', 'stripe']; answer_rca2_wait_ms: Final answer missing expected value ~2410.0 (parsed: [])
- `eval-rca-03` (attempt 1): answer_rules_out_inventory: Answer missing any of: ['no', 'not']; answer_real_culprits: Answer missing required fact(s): ['checkout', 'payments']; answer_inventory_metric: Final answer missing expected value ~1.0 (parsed: [])
