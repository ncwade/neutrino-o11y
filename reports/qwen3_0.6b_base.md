## Benchmark Report: Qwen3-0.6B-4bit (base)

- **Model**: `qwen3-0.6b-base`
- **Base URL**: `http://127.0.0.1:8001/v1`
- **Tasks**: 24 (k=1, max_steps=8)
- **Pass@1**: 0.0% (0/24)
- **Pass^1**: 0.0%
- **Tool-Error Recovery**: 0.0% (0/41)
- **Avg Latency / Attempt**: 3.72s
- **Avg Steps / Attempt**: 3.75
- **Tokens/sec**: 85.5

| Category | Tasks | Pass@1 | Pass^k | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: |
| `promql` | 4 | 0.0% | 0.0% | 5.22 |
| `logql` | 4 | 0.0% | 0.0% | 5.09 |
| `traceql` | 4 | 0.0% | 0.0% | 3.77 |
| `dashboards` | 4 | 0.0% | 0.0% | 2.84 |
| `incident_rca` | 4 | 0.0% | 0.0% | 1.58 |
| `error_recovery` | 4 | 0.0% | 0.0% | 3.81 |

### Failed Attempts

- `eval-promql-01` (attempt 1): promql_total_rps: No successful query_prometheus call recorded; answer_rps_120: Final answer missing expected value ~120.0 (parsed: [5.0, 1.0, 5.0, 2.0, 5.0])
- `eval-promql-02` (attempt 1): promql_5xx_ratio: No successful query_prometheus call recorded; answer_error_ratio: Final answer missing expected value ~10.0 (parsed: [])
- `eval-promql-03` (attempt 1): promql_p99_latency: No successful query_prometheus call recorded; answer_p99: Final answer missing expected value ~2.45 (parsed: [5.0])
- `eval-promql-04` (attempt 1): promql_db_pool_query: No query_prometheus call passed all checks. Last failure: missing required metric 'db_pool_connections_in_use'
- `eval-logql-01` (attempt 1): called_list_loki_label_names: Tool 'list_loki_label_names' never succeeded (all calls errored); logql_checkout_oom: No successful query_loki_logs call recorded; answer_oom_facts: Answer missing required fact(s): ['checkout-7d9f8c-a1b2', 'tr-chk-oom-001']
- `eval-logql-02` (attempt 1): logql_payments_logfmt: No successful query_loki_logs call recorded; answer_pool_log_facts: Answer missing required fact(s): ['primary', '2410', 'tr-chk-pay-001']
- `eval-logql-03` (attempt 1): logql_gw_count_over_time: No successful query_loki_logs call recorded; answer_gw_error_count: Final answer missing expected value ~4.0 (parsed: [15.0]); answer_gw_upstreams: Answer missing required fact(s): ['checkout', 'payments']
- `eval-logql-04` (attempt 1): logql_inventory_deadlock: No successful query_loki_logs call recorded; answer_warehouses: Answer missing required fact(s): ['us-east-1', 'deadlock', 'eu-west-1', 'out_of_stock']
- `eval-traceql-01` (attempt 1): traceql_payments_error: No successful search_traces call recorded; called_get_trace: Tool 'get_trace' was never called; answer_span_cause: Answer missing any of: ['postgres', 'db.pool.exhausted']; answer_trace_id: Answer missing any of: ['tr-e2e-001', 'tr-chk-pay-001']
- `eval-traceql-02` (attempt 1): traceql_duration_filter: No successful search_traces call recorded
- `eval-traceql-03` (attempt 1): traceql_structural_chain: No successful search_traces call recorded; answer_e2e_chain: Answer missing required fact(s): ['payments']
- `eval-traceql-04` (attempt 1): traceql_postgres_errors: No successful search_traces call recorded; called_get_trace: Tool 'get_trace' was never called; answer_db_duration_ms: Final answer missing expected value ~2410.0 (parsed: []); answer_db_name: Answer missing required fact(s): ['payments-db']
- `eval-dash-01` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_commerce_overview_fixed: Checkout 5xx Rate (BROKEN SYNTAX) target[0]: Invalid PromQL (promql_parser): unexpected end of input inside brackets; Checkout 5xx Rate (BROKEN SYNTAX): missing fieldConfig.defaults.unit; Checkout 5xx Rate (BROKEN SYNTAX): missing fieldConfig.defaults.thresholds.steps (>=2 steps); Payments Requests (WRONG METRIC): missing fieldConfig.defaults.unit; Payments Requests (WRONG METRIC): missing fieldConfig.defaults.thresholds.steps (>=2 steps); dashboard queries still contain forbidden substring 'http_req_count_total'
- `eval-dash-02` (attempt 1): called_get_dashboard_by_uid: Tool 'get_dashboard_by_uid' was never called; called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_payments_slo_fixed: Payments Error Ratio: invalid datasource uid 'prom-wrong-uid'; Payments Error Ratio target[0]: invalid datasource uid 'prom-wrong-uid'; overlapping panels: 1 and 2
- `eval-dash-03` (attempt 1): dashboard_checkout_latency_authored: panel index-0: missing/invalid gridPos; panel index-0: missing targets; panel index-0: missing fieldConfig.defaults.thresholds.steps (>=2 steps); panel index-1: missing/invalid gridPos; panel index-1: missing targets; panel index-1: missing fieldConfig.defaults.thresholds.steps (>=2 steps); panel index-2: missing/invalid gridPos; panel index-2: missing targets; panel index-2: missing fieldConfig.defaults.thresholds.steps (>=2 steps); dashboard queries missing required substring 'histogram_quantile'; dashboard queries missing required substring 'http_requests_total'; dashboard missing required datasource 'prom-prod-main'
- `eval-dash-04` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_inventory_health_authored: Dashboard JSON missing or not an object
- `eval-rca-01` (attempt 1): rca_used_metrics: Tool 'query_prometheus' was never called; rca_used_logs: Tool 'query_loki_logs' was never called; rca_used_traces: Tool 'search_traces' was never called; answer_rca_entities: Answer missing required fact(s): ['checkout-7d9f8c-a1b2', 'OOMKilled', 'payments']; answer_rca_pool: Final answer missing expected value ~100.0 (parsed: [])
- `eval-rca-02` (attempt 1): rca2_used_metrics: Tool 'query_prometheus' was never called; rca2_used_logs: Tool 'query_loki_logs' was never called; answer_rca2_facts: Answer missing required fact(s): ['stripe']; answer_rca2_wait_ms: Final answer missing expected value ~2410.0 (parsed: [5.0, 10.0, 5.0, 7.0, 4.0, 1.92, 100.0, 100.0, 100.0, 2.83, 5.0, 10.0])
- `eval-rca-03` (attempt 1): rca3_used_metrics: Tool 'query_prometheus' was never called; rca3_used_logs: Tool 'query_loki_logs' was never called; rca3_used_traces: Tool 'search_traces' was never called; answer_real_culprits: Answer missing required fact(s): ['checkout', 'payments']; answer_inventory_metric: Final answer missing expected value ~1.0 (parsed: [5.0])
- `eval-rca-04` (attempt 1): rca4_used_alerts: Tool 'list_alert_rules' was never called; rca4_inspected_trace: Tool 'get_trace' was never called; rca4_used_logs: Tool 'query_loki_logs' was never called; answer_rca4_correlation: Answer missing required fact(s): ['CheckoutPodOOMKilled', 'PaymentsDBPoolExhausted']; answer_rca4_remediation: Answer missing required fact(s): ['memory', 'pool']
- `eval-err-01` (attempt 1): err1_discovered_metrics: Tool 'list_prometheus_metric_names' never succeeded (all calls errored); err1_recovered_promql: Expected at least one successful call to 'query_prometheus'; err1_used_real_metric: No successful query_prometheus call recorded; answer_err1_rps: Final answer missing expected value ~120.0 (parsed: [5.0, 1.0, 2.0, 1.0, 2.0, 5.0])
- `eval-err-02` (attempt 1): err2_recovered_syntax: Hit error on 'query_prometheus' and never recovered with a successful call; err2_fixed_histogram_query: No successful query_prometheus call recorded; answer_err2_p99: Final answer missing expected value ~2.43 (parsed: [19.5])
- `eval-err-03` (attempt 1): err3_discovered_labels: Tool 'list_loki_label_names' never succeeded (all calls errored); err3_recovered_logql: Expected at least one successful call to 'query_loki_logs'; err3_used_service_label: No successful query_loki_logs call recorded; answer_err3_findings: Answer missing required fact(s): ['OOMKilled', 'checkout-7d9f8c-a1b2']
- `eval-err-04` (attempt 1): err4_searched_traces: Tool 'search_traces' never succeeded (all calls errored); err4_recovered_get_trace: Hit error on 'get_trace' and never recovered with a successful call; answer_err4_trace: Answer missing required fact(s): ['tr-e2e-001', 'payments']
