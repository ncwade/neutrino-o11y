## Benchmark Report: W6: Neutrino-2 (+v3-fadapt s=0.25)

- **Model**: `neutrino-2`
- **Base URL**: `http://127.0.0.1:8000/v1`
- **Tasks**: 24 (k=1, max_steps=8)
- **Pass@1**: 75.0% (18/24)
- **Pass^1**: 75.0%
- **Tool-Error Recovery**: 90.9% (10/11)
- **Avg Latency / Attempt**: 21.64s
- **Avg Steps / Attempt**: 4.50
- **Tokens/sec**: 27.9

| Category | Tasks | Pass@1 | Pass^k | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: |
| `promql` | 4 | 75.0% | 75.0% | 19.93 |
| `logql` | 4 | 75.0% | 75.0% | 14.77 |
| `traceql` | 4 | 100.0% | 100.0% | 15.30 |
| `dashboards` | 4 | 25.0% | 25.0% | 28.63 |
| `incident_rca` | 4 | 75.0% | 75.0% | 36.56 |
| `error_recovery` | 4 | 100.0% | 100.0% | 14.68 |

### Failed Attempts

- `eval-promql-03` (attempt 1): promql_p99_latency: No query_prometheus call passed all checks. Last failure: missing required function/aggregator 'histogram_quantile'; missing grouping label 'le' in by/without clause; Expected ~2.45 (rel_tol=0.05, abs_tol=0.1), got [452.0]; answer_p99: Final answer missing expected value ~2.45 (parsed: [])
- `eval-logql-03` (attempt 1): answer_gw_error_count: Final answer missing expected value ~4.0 (parsed: [5.0, 5.0, 5.0, 5.0, 3.0, 503.0, 500.0, 503.0, 1.0, 1.0, 1.0, 1.0])
- `eval-dash-02` (attempt 1): dashboard_payments_slo_fixed: Payments DB Pool In Use: gridPos out of 24-column bounds ({'x': 14, 'y': 0, 'w': 12, 'h': 8})
- `eval-dash-03` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_checkout_latency_authored: Dashboard JSON missing or not an object
- `eval-dash-04` (attempt 1): dashboard_inventory_health_authored: Inventory stock reserve failures: missing/invalid gridPos; Inventory logs: missing/invalid gridPos
- `eval-rca-03` (attempt 1): answer_rules_out_inventory: Answer missing any of: ['no', 'not']; answer_real_culprits: Answer missing required fact(s): ['checkout', 'payments']; answer_inventory_metric: Final answer missing expected value ~1.0 (parsed: [])
