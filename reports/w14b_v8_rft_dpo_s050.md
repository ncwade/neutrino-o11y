## Benchmark Report: W14B: Neutrino-2 (+v8-rft-dpo s=0.50)

- **Model**: `neutrino-2`
- **Base URL**: `http://127.0.0.1:8000/v1`
- **Tasks**: 24 (k=1, max_steps=8)
- **Pass@1**: 79.2% (19/24)
- **Pass^1**: 79.2%
- **Tool-Error Recovery**: 84.2% (16/19)
- **Avg Latency / Attempt**: 22.22s
- **Avg Steps / Attempt**: 4.83
- **Tokens/sec**: 26.2

| Category | Tasks | Pass@1 | Pass^k | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: |
| `promql` | 4 | 75.0% | 75.0% | 19.39 |
| `logql` | 4 | 100.0% | 100.0% | 13.33 |
| `traceql` | 4 | 100.0% | 100.0% | 15.55 |
| `dashboards` | 4 | 25.0% | 25.0% | 28.05 |
| `incident_rca` | 4 | 75.0% | 75.0% | 39.50 |
| `error_recovery` | 4 | 100.0% | 100.0% | 17.49 |

### Failed Attempts

- `eval-promql-03` (attempt 1): promql_p99_latency: No query_prometheus call passed all checks. Last failure: missing required function/aggregator 'rate'; missing grouping label 'le' in by/without clause; No numeric samples returned (expected 2.45); answer_p99: Final answer missing expected value ~2.45 (parsed: [])
- `eval-dash-02` (attempt 1): dashboard_payments_slo_fixed: Payments DB Pool In Use: gridPos out of 24-column bounds ({'x': 14, 'y': 0, 'w': 12, 'h': 8})
- `eval-dash-03` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_checkout_latency_authored: Dashboard JSON missing or not an object
- `eval-dash-04` (attempt 1): dashboard_inventory_health_authored: Inventory stock reserve failures: missing/invalid gridPos; Inventory logs: missing/invalid gridPos
- `eval-rca-03` (attempt 1): answer_rules_out_inventory: Answer missing any of: ['no', 'not']; answer_real_culprits: Answer missing required fact(s): ['checkout', 'payments']; answer_inventory_metric: Final answer missing expected value ~1.0 (parsed: [])
