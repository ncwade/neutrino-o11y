## Benchmark Report: Neutrino-2 (raw)

- **Model**: `neutrino-2`
- **Base URL**: `http://127.0.0.1:8000/v1`
- **Tasks**: 24 (k=1, max_steps=8)
- **Pass@1**: 75.0% (18/24)
- **Pass^1**: 75.0%
- **Tool-Error Recovery**: 100.0% (10/10)
- **Avg Latency / Attempt**: 21.92s
- **Avg Steps / Attempt**: 4.92
- **Tokens/sec**: 30.6

| Category | Tasks | Pass@1 | Pass^k | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: |
| `promql` | 4 | 75.0% | 75.0% | 20.20 |
| `logql` | 4 | 75.0% | 75.0% | 17.59 |
| `traceql` | 4 | 100.0% | 100.0% | 14.70 |
| `dashboards` | 4 | 25.0% | 25.0% | 26.85 |
| `incident_rca` | 4 | 75.0% | 75.0% | 36.88 |
| `error_recovery` | 4 | 100.0% | 100.0% | 15.31 |

### Failed Attempts

- `eval-promql-03` (attempt 1): promql_p99_latency: No query_prometheus call passed all checks. Last failure: missing grouping label 'le' in by/without clause; No numeric samples returned (expected 2.45); answer_p99: Final answer missing expected value ~2.45 (parsed: [])
- `eval-logql-03` (attempt 1): answer_gw_error_count: Final answer missing expected value ~4.0 (parsed: [5.0, 5.0, 5.0, 2026.0, 12.0, 20.0, 38.0, 0.0, 3.0, 14.0, 35.0, 20.0])
- `eval-dash-01` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_commerce_overview_fixed: Checkout 5xx Rate (BROKEN SYNTAX) target[0]: Invalid PromQL (promql_parser): unexpected end of input inside brackets; Checkout 5xx Rate (BROKEN SYNTAX): missing fieldConfig.defaults.unit; Checkout 5xx Rate (BROKEN SYNTAX): missing fieldConfig.defaults.thresholds.steps (>=2 steps); Payments Requests (WRONG METRIC): missing fieldConfig.defaults.unit; Payments Requests (WRONG METRIC): missing fieldConfig.defaults.thresholds.steps (>=2 steps); dashboard queries still contain forbidden substring 'http_req_count_total'
- `eval-dash-03` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_checkout_latency_authored: Dashboard JSON missing or not an object
- `eval-dash-04` (attempt 1): dashboard_inventory_health_authored: Inventory Stock Reserve Failures: missing/invalid gridPos; Inventory Logs: missing/invalid gridPos
- `eval-rca-03` (attempt 1): answer_rules_out_inventory: Answer missing any of: ['no', 'not']; answer_real_culprits: Answer missing required fact(s): ['checkout', 'payments']; answer_inventory_metric: Final answer missing expected value ~1.0 (parsed: [])
