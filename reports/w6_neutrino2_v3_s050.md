## Benchmark Report: W6: Neutrino-2 (+v3-fadapt s=0.50)

- **Model**: `neutrino-2`
- **Base URL**: `http://127.0.0.1:8000/v1`
- **Tasks**: 24 (k=1, max_steps=8)
- **Pass@1**: 75.0% (18/24)
- **Pass^1**: 75.0%
- **Tool-Error Recovery**: 100.0% (7/7)
- **Avg Latency / Attempt**: 22.60s
- **Avg Steps / Attempt**: 4.38
- **Tokens/sec**: 26.7

| Category | Tasks | Pass@1 | Pass^k | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: |
| `promql` | 4 | 75.0% | 75.0% | 18.60 |
| `logql` | 4 | 75.0% | 75.0% | 18.32 |
| `traceql` | 4 | 100.0% | 100.0% | 12.99 |
| `dashboards` | 4 | 25.0% | 25.0% | 26.59 |
| `incident_rca` | 4 | 75.0% | 75.0% | 44.38 |
| `error_recovery` | 4 | 100.0% | 100.0% | 14.70 |

### Failed Attempts

- `eval-promql-03` (attempt 1): promql_p99_latency: No query_prometheus call passed all checks. Last failure: missing required function/aggregator 'histogram_quantile'; missing required function/aggregator 'rate'; missing grouping label 'le' in by/without clause; Expected ~2.45 (rel_tol=0.05, abs_tol=0.1), got [452.0]; answer_p99: Final answer missing expected value ~2.45 (parsed: [])
- `eval-logql-03` (attempt 1): answer_gw_error_count: Final answer missing expected value ~4.0 (parsed: [5.0, 5.0, 5.0, 3.0, 503.0, 500.0, 503.0, 1.0, 504.0, 1.0, 2.0, 1.0])
- `eval-dash-02` (attempt 1): dashboard_payments_slo_fixed: Payments DB Pool In Use: gridPos out of 24-column bounds ({'x': 14, 'y': 0, 'w': 12, 'h': 8})
- `eval-dash-03` (attempt 1): dashboard_checkout_latency_authored: Total Request Rate: missing/invalid gridPos; Total Request Rate: missing fieldConfig.defaults.thresholds.steps (>=2 steps); 5xx Error Ratio: missing/invalid gridPos; 5xx Error Ratio: missing fieldConfig.defaults.thresholds.steps (>=2 steps); p99 Latency: missing/invalid gridPos; p99 Latency: missing fieldConfig.defaults.thresholds.steps (>=2 steps)
- `eval-dash-04` (attempt 1): dashboard_inventory_health_authored: Inventory stock reserve failures: missing/invalid gridPos; Inventory logs: missing/invalid gridPos
- `eval-rca-01` (attempt 1): answer_rca_entities: Answer missing required fact(s): ['checkout-7d9f8c-a1b2', 'OOMKilled', 'payments']; answer_rca_pool: Final answer missing expected value ~100.0 (parsed: [])
