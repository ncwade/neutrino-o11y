## Benchmark Report: W4: Neutrino-2 (+v2-fadapt s=0.25 +KV-Safe RAG)

- **Model**: `neutrino-2`
- **Base URL**: `http://127.0.0.1:8080/v1`
- **Tasks**: 24 (k=1, max_steps=8)
- **Pass@1**: 83.3% (20/24)
- **Pass^1**: 83.3%
- **Tool-Error Recovery**: 100.0% (9/9)
- **Avg Latency / Attempt**: 41.36s
- **Avg Steps / Attempt**: 4.71
- **Tokens/sec**: 15.3

| Category | Tasks | Pass@1 | Pass^k | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: |
| `promql` | 4 | 100.0% | 100.0% | 28.16 |
| `logql` | 4 | 75.0% | 75.0% | 41.09 |
| `traceql` | 4 | 100.0% | 100.0% | 39.91 |
| `dashboards` | 4 | 75.0% | 75.0% | 45.92 |
| `incident_rca` | 4 | 50.0% | 50.0% | 58.52 |
| `error_recovery` | 4 | 100.0% | 100.0% | 34.56 |

### Failed Attempts

- `eval-logql-03` (attempt 1): answer_gw_error_count: Final answer missing expected value ~4.0 (parsed: [5.0, 5.0, 5.0, 2026.0, 12.0, 20.0, 35.0, 20.0, 3.0, 503.0, 1.0, 500.0])
- `eval-dash-03` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_checkout_latency_authored: Dashboard JSON missing or not an object
- `eval-rca-01` (attempt 1): rca_used_logs: Tool 'query_loki_logs' was never called; rca_used_traces: Tool 'search_traces' was never called; answer_rca_entities: Answer missing required fact(s): ['checkout-7d9f8c-a1b2', 'OOMKilled', 'payments']; answer_rca_pool: Final answer missing expected value ~100.0 (parsed: [])
- `eval-rca-03` (attempt 1): answer_rules_out_inventory: Answer missing any of: ['no', 'not']; answer_real_culprits: Answer missing required fact(s): ['checkout', 'payments']; answer_inventory_metric: Final answer missing expected value ~1.0 (parsed: [])
