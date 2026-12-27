## Benchmark Report: W11: Neutrino-2 (+v6-rft-dpo s=0.50)

- **Model**: `neutrino-2`
- **Base URL**: `http://127.0.0.1:8000/v1`
- **Tasks**: 24 (k=1, max_steps=8)
- **Pass@1**: 75.0% (18/24)
- **Pass^1**: 75.0%
- **Tool-Error Recovery**: 100.0% (11/11)
- **Avg Latency / Attempt**: 21.32s
- **Avg Steps / Attempt**: 4.42
- **Tokens/sec**: 26.9

| Category | Tasks | Pass@1 | Pass^k | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: |
| `promql` | 4 | 75.0% | 75.0% | 18.43 |
| `logql` | 4 | 75.0% | 75.0% | 12.71 |
| `traceql` | 4 | 100.0% | 100.0% | 13.81 |
| `dashboards` | 4 | 25.0% | 25.0% | 25.47 |
| `incident_rca` | 4 | 75.0% | 75.0% | 43.71 |
| `error_recovery` | 4 | 100.0% | 100.0% | 13.79 |

### Failed Attempts

- `eval-promql-03` (attempt 1): promql_p99_latency: No query_prometheus call passed all checks. Last failure: missing grouping label 'le' in by/without clause; No numeric samples returned (expected 2.45); answer_p99: Final answer missing expected value ~2.45 (parsed: [])
- `eval-logql-03` (attempt 1): answer_gw_error_count: Final answer missing expected value ~4.0 (parsed: [5.0, 5.0, 2026.0, 12.0, 20.0, 35.0, 20.0, 3.0, 503.0, 500.0, 503.0, 1.0])
- `eval-dash-02` (attempt 1): dashboard_payments_slo_fixed: Payments DB Pool In Use: gridPos out of 24-column bounds ({'x': 14, 'y': 0, 'w': 12, 'h': 8})
- `eval-dash-03` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_checkout_latency_authored: Dashboard JSON missing or not an object
- `eval-dash-04` (attempt 1): dashboard_inventory_health_authored: Inventory stock reserve failures: missing/invalid gridPos; Inventory logs: missing/invalid gridPos
- `eval-rca-01` (attempt 1): answer_rca_entities: Answer missing required fact(s): ['checkout-7d9f8c-a1b2', 'OOMKilled', 'payments']; answer_rca_pool: Final answer missing expected value ~100.0 (parsed: [])
