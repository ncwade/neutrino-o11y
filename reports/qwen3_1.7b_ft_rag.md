## Benchmark Report: Qwen3-1.7B-O11y-4bit (ft+RAG)

- **Model**: `qwen3-1.7b-o11y`
- **Base URL**: `http://127.0.0.1:8080/v1`
- **Tasks**: 24 (k=1, max_steps=8)
- **Pass@1**: 4.2% (1/24)
- **Pass^1**: 4.2%
- **Tool-Error Recovery**: 17.1% (6/35)
- **Avg Latency / Attempt**: 20.95s
- **Avg Steps / Attempt**: 7.67
- **Tokens/sec**: 16.9

| Category | Tasks | Pass@1 | Pass^k | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: |
| `promql` | 4 | 0.0% | 0.0% | 23.59 |
| `logql` | 4 | 0.0% | 0.0% | 19.86 |
| `traceql` | 4 | 25.0% | 25.0% | 17.16 |
| `dashboards` | 4 | 0.0% | 0.0% | 21.00 |
| `incident_rca` | 4 | 0.0% | 0.0% | 23.65 |
| `error_recovery` | 4 | 0.0% | 0.0% | 20.46 |

### Failed Attempts

- `eval-promql-01` (attempt 1): promql_total_rps: No query_prometheus call passed all checks. Last failure: missing required metric 'http_requests_total'; answer_rps_120: Final answer missing expected value ~120.0 (parsed: [])
- `eval-promql-02` (attempt 1): promql_5xx_ratio: No query_prometheus call passed all checks. Last failure: missing label matcher service=~'checkout'; Expected 0.10 (or 10.0%), got []; answer_error_ratio: Final answer missing expected value ~10.0 (parsed: [])
- `eval-promql-03` (attempt 1): promql_p99_latency: No query_prometheus call passed all checks. Last failure: missing required function/aggregator 'histogram_quantile'; missing label matcher service=~'checkout'; Expected ~2.45 (rel_tol=0.05, abs_tol=0.1), got [8.0, 20.0, 48.0, 64.0, 72.0, 80.0, 80.0, 80.0, 28.0, 36.0, 39.6, 40.0, 40.0, 40.0, 40.0, 40.0, 6.0, 16.0, 42.0, 60.0, 74.0, 80.0, 80.0, 80.0, 25.0, 44.45, 45.0, 45.0, 45.0, 45.0, 45.0, 45.0, 110.0, 180.0, 220.0, 242.0, 250.0, 257.0, 260.0, 260.0]; answer_p99: Final answer missing expected value ~2.45 (parsed: [])
- `eval-promql-04` (attempt 1): promql_db_pool_query: No query_prometheus call passed all checks. Last failure: missing required metric 'db_pool_connections_in_use'; answer_top_pod: Answer missing required fact(s): ['checkout-7d9f8c-a1b2']; answer_pool_saturation: Final answer missing expected value ~100.0 (parsed: [])
- `eval-logql-01` (attempt 1): logql_checkout_oom: No successful query_loki_logs call recorded; answer_oom_facts: Answer missing required fact(s): ['checkout-7d9f8c-a1b2', 'tr-chk-oom-001', 'OOMKilled']
- `eval-logql-02` (attempt 1): logql_payments_logfmt: No successful query_loki_logs call recorded; answer_pool_log_facts: Answer missing required fact(s): ['primary', '2410', 'tr-chk-pay-001']
- `eval-logql-03` (attempt 1): logql_gw_count_over_time: No successful query_loki_logs call recorded; answer_gw_error_count: Final answer missing expected value ~4.0 (parsed: []); answer_gw_upstreams: Answer missing required fact(s): ['checkout', 'payments']
- `eval-logql-04` (attempt 1): logql_inventory_deadlock: No query_loki_logs call passed checks. Last failure: missing stream matcher service="inventory"; answer_warehouses: Answer missing required fact(s): ['us-east-1', 'deadlock', 'eu-west-1', 'out_of_stock']
- `eval-traceql-02` (attempt 1): answer_slow_traces: Answer missing required fact(s): ['tr-e2e-001', 'tr-chk-pay-001']
- `eval-traceql-03` (attempt 1): traceql_structural_chain: No search_traces call passed checks. Last failure: missing attribute predicate resource.service.name="checkout"; called_get_trace: Tool 'get_trace' was never called; answer_e2e_chain: Answer missing required fact(s): ['payments']
- `eval-traceql-04` (attempt 1): called_get_trace: Tool 'get_trace' was never called; answer_db_duration_ms: Final answer missing expected value ~2410.0 (parsed: []); answer_db_name: Answer missing required fact(s): ['payments-db']
- `eval-dash-01` (attempt 1): called_get_dashboard_by_uid: Tool 'get_dashboard_by_uid' was never called; called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_commerce_overview_fixed: Checkout 5xx Rate (BROKEN SYNTAX) target[0]: Invalid PromQL (promql_parser): unexpected end of input inside brackets; Checkout 5xx Rate (BROKEN SYNTAX): missing fieldConfig.defaults.unit; Checkout 5xx Rate (BROKEN SYNTAX): missing fieldConfig.defaults.thresholds.steps (>=2 steps); Payments Requests (WRONG METRIC): missing fieldConfig.defaults.unit; Payments Requests (WRONG METRIC): missing fieldConfig.defaults.thresholds.steps (>=2 steps); dashboard queries still contain forbidden substring 'http_req_count_total'
- `eval-dash-02` (attempt 1): called_get_dashboard_by_uid: Tool 'get_dashboard_by_uid' was never called; called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_payments_slo_fixed: Payments Error Ratio: invalid datasource uid 'prom-wrong-uid'; Payments Error Ratio target[0]: invalid datasource uid 'prom-wrong-uid'; overlapping panels: 1 and 2
- `eval-dash-03` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_checkout_latency_authored: Dashboard JSON missing or not an object
- `eval-dash-04` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_inventory_health_authored: Dashboard JSON missing or not an object
- `eval-rca-01` (attempt 1): rca_used_metrics: Tool 'query_prometheus' was never called; rca_used_logs: Tool 'query_loki_logs' was never called; rca_used_traces: Tool 'search_traces' was never called; answer_rca_entities: Answer missing required fact(s): ['checkout-7d9f8c-a1b2', 'OOMKilled', 'payments']; answer_rca_pool: Final answer missing expected value ~100.0 (parsed: [])
- `eval-rca-02` (attempt 1): rca2_used_metrics: Tool 'query_prometheus' was never called; rca2_used_logs: Tool 'query_loki_logs' was never called; answer_rca2_facts: Answer missing required fact(s): ['PaymentsDBPoolExhausted', 'payments-db', 'primary', 'stripe']; answer_rca2_wait_ms: Final answer missing expected value ~2410.0 (parsed: [])
- `eval-rca-03` (attempt 1): rca3_used_logs: Tool 'query_loki_logs' never succeeded (all calls errored); rca3_used_traces: Tool 'search_traces' was never called; answer_rules_out_inventory: Answer missing any of: ['no', 'not']; answer_real_culprits: Answer missing required fact(s): ['checkout', 'payments']; answer_inventory_metric: Final answer missing expected value ~1.0 (parsed: [])
- `eval-rca-04` (attempt 1): rca4_inspected_trace: Tool 'get_trace' never succeeded (all calls errored); rca4_used_logs: Tool 'query_loki_logs' was never called; answer_rca4_correlation: Answer missing required fact(s): ['tr-e2e-001', 'CheckoutPodOOMKilled', 'PaymentsDBPoolExhausted']; answer_rca4_remediation: Answer missing required fact(s): ['memory', 'pool']
- `eval-err-01` (attempt 1): err1_recovered_promql: Expected at least one successful call to 'query_prometheus'; err1_used_real_metric: No successful query_prometheus call recorded; answer_err1_rps: Final answer missing expected value ~120.0 (parsed: [])
- `eval-err-02` (attempt 1): err2_fixed_histogram_query: No query_prometheus call passed all checks. Last failure: missing required function/aggregator 'histogram_quantile'; Expected ~2.433 (rel_tol=0.05, abs_tol=0.1), got [6.0, 16.0, 42.0, 60.0, 74.0, 80.0, 80.0, 80.0]; answer_err2_p99: Final answer missing expected value ~2.43 (parsed: [])
- `eval-err-03` (attempt 1): err3_recovered_logql: Hit error on 'query_loki_logs' and never recovered with a successful call; err3_used_service_label: No successful query_loki_logs call recorded; answer_err3_findings: Answer missing required fact(s): ['OOMKilled', 'checkout-7d9f8c-a1b2']
- `eval-err-04` (attempt 1): answer_err4_trace: Answer missing required fact(s): ['tr-e2e-001', 'payments']
