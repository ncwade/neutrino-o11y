## Benchmark Report: W6: Neutrino-2 (+v3-fadapt s=0.50 +KV-Safe RAG)

- **Model**: `neutrino-2`
- **Base URL**: `http://127.0.0.1:8080/v1`
- **Tasks**: 24 (k=1, max_steps=8)
- **Pass@1**: 75.0% (18/24)
- **Pass^1**: 75.0%
- **Tool-Error Recovery**: 33.3% (4/12)
- **Avg Latency / Attempt**: 23.96s
- **Avg Steps / Attempt**: 4.50
- **Tokens/sec**: 24.3

| Category | Tasks | Pass@1 | Pass^k | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: |
| `promql` | 4 | 75.0% | 75.0% | 15.56 |
| `logql` | 4 | 50.0% | 50.0% | 16.80 |
| `traceql` | 4 | 100.0% | 100.0% | 14.30 |
| `dashboards` | 4 | 75.0% | 75.0% | 32.06 |
| `incident_rca` | 4 | 50.0% | 50.0% | 45.73 |
| `error_recovery` | 4 | 100.0% | 100.0% | 19.28 |

### Failed Attempts

- `eval-promql-02` (attempt 1): promql_5xx_ratio: No query_prometheus call passed all checks. Last failure: Expected 0.10 (or 10.0%), got []; answer_error_ratio: Final answer missing expected value ~10.0 (parsed: [5.0, 5.0, 0.0, 0.0, 120.0, 5.0, 5.0, 0.0, 0.0, 120.0, 0.0, 0.0])
- `eval-logql-02` (attempt 1): answer_pool_log_facts: Answer missing required fact(s): ['primary', '2410', 'tr-chk-pay-001']
- `eval-logql-03` (attempt 1): answer_gw_error_count: Final answer missing expected value ~4.0 (parsed: [5.0, 5.0, 5.0, 5.0, 3.0, 503.0, 500.0, 503.0, 1.0, 504.0, 5.0, 200.0])
- `eval-dash-03` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_checkout_latency_authored: Dashboard JSON missing or not an object
- `eval-rca-02` (attempt 1): answer_rca2_facts: Answer missing required fact(s): ['PaymentsDBPoolExhausted', 'payments-db', 'primary', 'stripe']; answer_rca2_wait_ms: Final answer missing expected value ~2410.0 (parsed: [])
- `eval-rca-03` (attempt 1): answer_rules_out_inventory: Answer missing any of: ['no', 'not']; answer_real_culprits: Answer missing required fact(s): ['checkout', 'payments']; answer_inventory_metric: Final answer missing expected value ~1.0 (parsed: [])
