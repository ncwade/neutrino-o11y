## Benchmark Report: W16A: Qwen3-8B-4bit (base, RAG=off)

- **Model**: `qwen3-8b-4bit`
- **Base URL**: `http://127.0.0.1:8001/v1`
- **Tasks**: 24 (k=1, max_steps=8)
- **Pass@1**: 33.3% (8/24)
- **Pass^1**: 33.3%
- **Tool-Error Recovery**: 45.5% (10/22)
- **Avg Latency / Attempt**: 15.20s
- **Avg Steps / Attempt**: 4.71
- **Tokens/sec**: 21.4

| Category | Tasks | Pass@1 | Pass^k | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: |
| `promql` | 4 | 50.0% | 50.0% | 15.01 |
| `logql` | 4 | 25.0% | 25.0% | 11.52 |
| `traceql` | 4 | 25.0% | 25.0% | 10.06 |
| `dashboards` | 4 | 25.0% | 25.0% | 20.38 |
| `incident_rca` | 4 | 25.0% | 25.0% | 18.59 |
| `error_recovery` | 4 | 50.0% | 50.0% | 15.63 |

### Failed Attempts

- `eval-promql-02` (attempt 1): promql_5xx_ratio: No query_prometheus call passed all checks. Last failure: Expected 0.10 (or 10.0%), got [12.0]; answer_error_ratio: Final answer missing expected value ~10.0 (parsed: [])
- `eval-promql-03` (attempt 1): promql_p99_latency: No query_prometheus call passed all checks. Last failure: missing label matcher service=~'checkout'
- `eval-logql-01` (attempt 1): logql_checkout_oom: No query_loki_logs call passed checks. Last failure: missing line filter containing 'OOMKilled'
- `eval-logql-02` (attempt 1): logql_payments_logfmt: No successful query_loki_logs call recorded; answer_pool_log_facts: Answer missing required fact(s): ['primary', '2410', 'tr-chk-pay-001']
- `eval-logql-04` (attempt 1): answer_warehouses: Answer missing required fact(s): ['eu-west-1']
- `eval-traceql-01` (attempt 1): traceql_payments_error: No search_traces call passed checks. Last failure: missing status=error; called_get_trace: Tool 'get_trace' never succeeded (all calls errored); answer_span_cause: Answer missing any of: ['postgres', 'db.pool.exhausted']; answer_trace_id: Answer missing any of: ['tr-e2e-001', 'tr-chk-pay-001']
- `eval-traceql-03` (attempt 1): traceql_structural_chain: No search_traces call passed checks. Last failure: missing attribute predicate resource.service.name="checkout"; called_get_trace: Tool 'get_trace' was never called; answer_e2e_chain: Answer missing required fact(s): ['tr-e2e-001', 'payments']
- `eval-traceql-04` (attempt 1): traceql_postgres_errors: No search_traces call passed checks. Last failure: missing status=error
- `eval-dash-02` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_payments_slo_fixed: Payments Error Ratio: invalid datasource uid 'prom-wrong-uid'; Payments Error Ratio target[0]: invalid datasource uid 'prom-wrong-uid'; overlapping panels: 1 and 2
- `eval-dash-03` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_checkout_latency_authored: Dashboard JSON missing or not an object
- `eval-dash-04` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_inventory_health_authored: Dashboard JSON missing or not an object
- `eval-rca-01` (attempt 1): rca_used_logs: Tool 'query_loki_logs' was never called; rca_used_traces: Tool 'search_traces' was never called; answer_rca_entities: Answer missing required fact(s): ['checkout-7d9f8c-a1b2', 'OOMKilled', 'payments']; answer_rca_pool: Final answer missing expected value ~100.0 (parsed: [])
- `eval-rca-02` (attempt 1): rca2_used_metrics: Tool 'query_prometheus' was never called; rca2_used_logs: Tool 'query_loki_logs' was never called; answer_rca2_facts: Answer missing required fact(s): ['payments-db', 'stripe']; answer_rca2_wait_ms: Final answer missing expected value ~2410.0 (parsed: [])
- `eval-rca-03` (attempt 1): rca3_used_metrics: Tool 'query_prometheus' never succeeded (all calls errored); rca3_used_logs: Tool 'query_loki_logs' was never called; rca3_used_traces: Tool 'search_traces' was never called; answer_rules_out_inventory: Answer missing any of: ['no', 'not']; answer_real_culprits: Answer missing required fact(s): ['checkout', 'payments']; answer_inventory_metric: Final answer missing expected value ~1.0 (parsed: [])
- `eval-err-01` (attempt 1): answer_err1_rps: Final answer missing expected value ~120.0 (parsed: [])
- `eval-err-04` (attempt 1): err4_recovered_get_trace: Hit error on 'get_trace' and never recovered with a successful call; answer_err4_trace: Answer missing required fact(s): ['tr-e2e-001']
