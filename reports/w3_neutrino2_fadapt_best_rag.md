## Benchmark Report: W3: Neutrino-2 (+fadapt s=0.50 +KV-Safe RAG)

- **Model**: `neutrino-2`
- **Base URL**: `http://127.0.0.1:8080/v1`
- **Tasks**: 24 (k=1, max_steps=8)
- **Pass@1**: 91.7% (22/24)
- **Pass^1**: 91.7%
- **Tool-Error Recovery**: 100.0% (13/13)
- **Avg Latency / Attempt**: 44.44s
- **Avg Steps / Attempt**: 4.71
- **Tokens/sec**: 15.6

| Category | Tasks | Pass@1 | Pass^k | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: |
| `promql` | 4 | 100.0% | 100.0% | 27.90 |
| `logql` | 4 | 75.0% | 75.0% | 42.25 |
| `traceql` | 4 | 100.0% | 100.0% | 40.63 |
| `dashboards` | 4 | 100.0% | 100.0% | 54.42 |
| `incident_rca` | 4 | 75.0% | 75.0% | 63.49 |
| `error_recovery` | 4 | 100.0% | 100.0% | 37.95 |

### Failed Attempts

- `eval-logql-03` (attempt 1): answer_gw_error_count: Final answer missing expected value ~4.0 (parsed: [5.0, 5.0, 5.0, 2026.0, 12.0, 20.0, 35.0, 20.0, 3.0, 503.0, 500.0, 1.0])
- `eval-rca-01` (attempt 1): rca_used_logs: Tool 'query_loki_logs' was never called; rca_used_traces: Tool 'search_traces' was never called; answer_rca_entities: Answer missing required fact(s): ['checkout-7d9f8c-a1b2', 'OOMKilled', 'payments']; answer_rca_pool: Final answer missing expected value ~100.0 (parsed: [])
