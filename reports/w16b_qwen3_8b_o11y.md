## Benchmark Report: W16B: Qwen3-8B-4bit-o11y (ft, RAG=off)

- **Model**: `qwen3-8b-o11y`
- **Base URL**: `http://127.0.0.1:8001/v1`
- **Tasks**: 24 (k=1, max_steps=8)
- **Pass@1**: 33.3% (8/24)
- **Pass^1**: 33.3%
- **Tool-Error Recovery**: 13.3% (4/30)
- **Avg Latency / Attempt**: 22.21s
- **Avg Steps / Attempt**: 5.88
- **Tokens/sec**: 17.8

| Category | Tasks | Pass@1 | Pass^k | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: |
| `promql` | 4 | 25.0% | 25.0% | 19.36 |
| `logql` | 4 | 0.0% | 0.0% | 16.23 |
| `traceql` | 4 | 100.0% | 100.0% | 8.44 |
| `dashboards` | 4 | 0.0% | 0.0% | 20.52 |
| `incident_rca` | 4 | 25.0% | 25.0% | 29.65 |
| `error_recovery` | 4 | 50.0% | 50.0% | 39.07 |

### Failed Attempts

- `eval-promql-02` (attempt 1): promql_5xx_ratio: No query_prometheus call passed all checks. Last failure: Expected 0.10 (or 10.0%), got [120.0]; answer_error_ratio: Final answer missing expected value ~10.0 (parsed: [])
- `eval-promql-03` (attempt 1): promql_p99_latency: No successful query_prometheus call recorded; answer_p99: Final answer missing expected value ~2.45 (parsed: [])
- `eval-promql-04` (attempt 1): answer_top_pod: Answer missing required fact(s): ['checkout-7d9f8c-a1b2']; answer_pool_saturation: Final answer missing expected value ~100.0 (parsed: [])
- `eval-logql-01` (attempt 1): logql_checkout_oom: No successful query_loki_logs call recorded; answer_oom_facts: Answer missing required fact(s): ['checkout-7d9f8c-a1b2', 'tr-chk-oom-001', 'OOMKilled']
- `eval-logql-02` (attempt 1): logql_payments_logfmt: No query_loki_logs call passed checks. Last failure: missing stream matcher service="payments"; answer_pool_log_facts: Answer missing required fact(s): ['primary']
- `eval-logql-03` (attempt 1): logql_gw_count_over_time: No query_loki_logs call passed checks. Last failure: missing stream matcher service="api-gateway"; answer_gw_error_count: Final answer missing expected value ~4.0 (parsed: [13.0])
- `eval-logql-04` (attempt 1): answer_warehouses: Answer missing required fact(s): ['us-east-1', 'deadlock', 'eu-west-1', 'out_of_stock']
- `eval-dash-01` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_commerce_overview_fixed: Checkout 5xx Rate (BROKEN SYNTAX) target[0]: Invalid PromQL (promql_parser): unexpected end of input inside brackets; Checkout 5xx Rate (BROKEN SYNTAX): missing fieldConfig.defaults.unit; Checkout 5xx Rate (BROKEN SYNTAX): missing fieldConfig.defaults.thresholds.steps (>=2 steps); Payments Requests (WRONG METRIC): missing fieldConfig.defaults.unit; Payments Requests (WRONG METRIC): missing fieldConfig.defaults.thresholds.steps (>=2 steps); dashboard queries still contain forbidden substring 'http_req_count_total'
- `eval-dash-02` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_payments_slo_fixed: Payments Error Ratio: invalid datasource uid 'prom-wrong-uid'; Payments Error Ratio target[0]: invalid datasource uid 'prom-wrong-uid'; overlapping panels: 1 and 2
- `eval-dash-03` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_checkout_latency_authored: Dashboard JSON missing or not an object
- `eval-dash-04` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_inventory_health_authored: Dashboard JSON missing or not an object
- `eval-rca-01` (attempt 1): rca_used_traces: Tool 'search_traces' never succeeded (all calls errored); answer_rca_entities: Answer missing required fact(s): ['checkout-7d9f8c-a1b2', 'OOMKilled', 'payments']; answer_rca_pool: Final answer missing expected value ~100.0 (parsed: [])
- `eval-rca-02` (attempt 1): answer_rca2_facts: Answer missing required fact(s): ['payments-db']
- `eval-rca-03` (attempt 1): rca3_used_logs: Tool 'query_loki_logs' was never called; rca3_used_traces: Tool 'search_traces' was never called; answer_rules_out_inventory: Answer missing any of: ['no', 'not']; answer_real_culprits: Answer missing required fact(s): ['checkout', 'payments']; answer_inventory_metric: Final answer missing expected value ~1.0 (parsed: [])
- `eval-err-01` (attempt 1): err1_recovered_promql: Hit error on 'query_prometheus' and never recovered with a successful call; err1_used_real_metric: No successful query_prometheus call recorded; answer_err1_rps: Final answer missing expected value ~120.0 (parsed: [])
- `eval-err-04` (attempt 1): err4_recovered_get_trace: Hit error on 'get_trace' and never recovered with a successful call; answer_err4_trace: Answer missing required fact(s): ['tr-e2e-001', 'payments']
