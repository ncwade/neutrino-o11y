## Benchmark Report: W2-C: Neutrino-2 (+fadapt)

- **Model**: `neutrino-2`
- **Base URL**: `http://127.0.0.1:8000/v1`
- **Tasks**: 24 (k=1, max_steps=8)
- **Pass@1**: 25.0% (6/24)
- **Pass^1**: 25.0%
- **Tool-Error Recovery**: 50.0% (4/8)
- **Avg Latency / Attempt**: 30.02s
- **Avg Steps / Attempt**: 2.88
- **Tokens/sec**: 43.7

| Category | Tasks | Pass@1 | Pass^k | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: |
| `promql` | 4 | 0.0% | 0.0% | 41.35 |
| `logql` | 4 | 25.0% | 25.0% | 16.57 |
| `traceql` | 4 | 0.0% | 0.0% | 38.49 |
| `dashboards` | 4 | 0.0% | 0.0% | 32.98 |
| `incident_rca` | 4 | 75.0% | 75.0% | 29.54 |
| `error_recovery` | 4 | 50.0% | 50.0% | 21.19 |

### Failed Attempts

- `eval-promql-01` (attempt 1): promql_total_rps: No successful query_prometheus call recorded; answer_rps_120: Final answer missing expected value ~120.0 (parsed: [])
- `eval-promql-02` (attempt 1): promql_5xx_ratio: No successful query_prometheus call recorded; answer_error_ratio: Final answer missing expected value ~10.0 (parsed: [])
- `eval-promql-03` (attempt 1): promql_p99_latency: No query_prometheus call passed all checks. Last failure: missing grouping label 'le' in by/without clause; No numeric samples returned (expected 2.45); answer_p99: Final answer missing expected value ~2.45 (parsed: [])
- `eval-promql-04` (attempt 1): promql_topk_memory: No successful query_prometheus call recorded; promql_db_pool_query: No successful query_prometheus call recorded; answer_top_pod: Answer missing required fact(s): ['checkout-7d9f8c-a1b2']; answer_pool_saturation: Final answer missing expected value ~100.0 (parsed: [])
- `eval-logql-02` (attempt 1): logql_payments_logfmt: No successful query_loki_logs call recorded; answer_pool_log_facts: Answer missing required fact(s): ['primary', '2410', 'tr-chk-pay-001']
- `eval-logql-03` (attempt 1): answer_gw_error_count: Final answer missing expected value ~4.0 (parsed: [5.0, 5.0, 3.0, 503.0, 500.0, 503.0, 1.0, 504.0])
- `eval-logql-04` (attempt 1): logql_inventory_deadlock: No successful query_loki_logs call recorded; answer_warehouses: Answer missing required fact(s): ['us-east-1', 'deadlock', 'eu-west-1', 'out_of_stock']
- `eval-traceql-01` (attempt 1): traceql_payments_error: No successful search_traces call recorded; called_get_trace: Tool 'get_trace' was never called; answer_span_cause: Answer missing any of: ['postgres', 'db.pool.exhausted']; answer_trace_id: Answer missing any of: ['tr-e2e-001', 'tr-chk-pay-001']
- `eval-traceql-02` (attempt 1): traceql_duration_filter: No successful search_traces call recorded; answer_slow_traces: Answer missing required fact(s): ['tr-e2e-001', 'tr-chk-pay-001']
- `eval-traceql-03` (attempt 1): traceql_structural_chain: No successful search_traces call recorded; called_get_trace: Tool 'get_trace' was never called; answer_e2e_chain: Answer missing required fact(s): ['tr-e2e-001', 'payments']
- `eval-traceql-04` (attempt 1): traceql_postgres_errors: No successful search_traces call recorded; called_get_trace: Tool 'get_trace' was never called; answer_db_duration_ms: Final answer missing expected value ~2410.0 (parsed: []); answer_db_name: Answer missing required fact(s): ['payments-db']
- `eval-dash-01` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_commerce_overview_fixed: Checkout 5xx Rate (BROKEN SYNTAX) target[0]: Invalid PromQL (promql_parser): unexpected end of input inside brackets; Checkout 5xx Rate (BROKEN SYNTAX): missing fieldConfig.defaults.unit; Checkout 5xx Rate (BROKEN SYNTAX): missing fieldConfig.defaults.thresholds.steps (>=2 steps); Payments Requests (WRONG METRIC): missing fieldConfig.defaults.unit; Payments Requests (WRONG METRIC): missing fieldConfig.defaults.thresholds.steps (>=2 steps); dashboard queries still contain forbidden substring 'http_req_count_total'
- `eval-dash-02` (attempt 1): dashboard_payments_slo_fixed: Payments DB Pool In Use: gridPos out of 24-column bounds ({'x': 14, 'y': 0, 'w': 12, 'h': 8})
- `eval-dash-03` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_checkout_latency_authored: Dashboard JSON missing or not an object
- `eval-dash-04` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_inventory_health_authored: Dashboard JSON missing or not an object
- `eval-rca-03` (attempt 1): rca3_used_logs: Tool 'query_loki_logs' was never called; answer_rules_out_inventory: Answer missing any of: ['no', 'not']; answer_real_culprits: Answer missing required fact(s): ['checkout', 'payments']; answer_inventory_metric: Final answer missing expected value ~1.0 (parsed: [])
- `eval-err-01` (attempt 1): err1_discovered_metrics: Tool 'list_prometheus_metric_names' was never called; err1_recovered_promql: Expected at least one successful call to 'query_prometheus'; err1_used_real_metric: No successful query_prometheus call recorded; answer_err1_rps: Final answer missing expected value ~120.0 (parsed: [])
- `eval-err-04` (attempt 1): err4_discovered_ds: Tool 'list_datasources' was never called; err4_searched_traces: Tool 'search_traces' was never called; err4_recovered_get_trace: Expected at least one successful call to 'get_trace'; answer_err4_trace: Answer missing required fact(s): ['tr-e2e-001', 'payments']
