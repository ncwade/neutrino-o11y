## Benchmark Report: W17: Neutrino-2 (+v9-rft-dpo s=0.25 + GW17 default)

- **Model**: `neutrino-2`
- **Base URL**: `http://127.0.0.1:8080/v1`
- **Tasks**: 24 (k=1, max_steps=8)
- **Pass@1**: 83.3% (20/24)
- **Pass^1**: 83.3%
- **Tool-Error Recovery**: 100.0% (11/11)
- **Avg Latency / Attempt**: 50.06s
- **Avg Steps / Attempt**: 5.04
- **Tokens/sec**: 13.8

| Category | Tasks | Pass@1 | Pass^k | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: |
| `promql` | 4 | 100.0% | 100.0% | 32.79 |
| `logql` | 4 | 75.0% | 75.0% | 38.29 |
| `traceql` | 4 | 75.0% | 75.0% | 32.75 |
| `dashboards` | 4 | 75.0% | 75.0% | 60.84 |
| `incident_rca` | 4 | 75.0% | 75.0% | 77.60 |
| `error_recovery` | 4 | 100.0% | 100.0% | 58.08 |

### Failed Attempts

- `eval-logql-03` (attempt 1): answer_gw_error_count: Final answer missing expected value ~4.0 (parsed: [5.0, 5.0, 5.0, 2026.0, 12.0, 20.0, 35.0, 20.0, 3.0, 503.0, 500.0, 503.0])
- `eval-traceql-03` (attempt 1): traceql_structural_chain: No search_traces call passed checks. Last failure: missing attribute predicate resource.service.name="checkout"
- `eval-dash-03` (attempt 1): called_update_dashboard: Tool 'update_dashboard' was never called; dashboard_checkout_latency_authored: Dashboard JSON missing or not an object
- `eval-rca-01` (attempt 1): rca_used_logs: Tool 'query_loki_logs' was never called; rca_used_traces: Tool 'search_traces' was never called; answer_rca_entities: Answer missing required fact(s): ['checkout-7d9f8c-a1b2', 'OOMKilled', 'payments']; answer_rca_pool: Final answer missing expected value ~100.0 (parsed: [])
