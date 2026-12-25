## Benchmark Report: W2-B: Neutrino-2 (+KV-Safe RAG)

- **Model**: `neutrino-2`
- **Base URL**: `http://127.0.0.1:8080/v1`
- **Tasks**: 24 (k=1, max_steps=8)
- **Pass@1**: 91.7% (22/24)
- **Pass^1**: 91.7%
- **Tool-Error Recovery**: 100.0% (11/11)
- **Avg Latency / Attempt**: 45.51s
- **Avg Steps / Attempt**: 4.88
- **Tokens/sec**: 16.2

| Category | Tasks | Pass@1 | Pass^k | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: |
| `promql` | 4 | 100.0% | 100.0% | 31.58 |
| `logql` | 4 | 75.0% | 75.0% | 41.65 |
| `traceql` | 4 | 100.0% | 100.0% | 40.26 |
| `dashboards` | 4 | 100.0% | 100.0% | 51.59 |
| `incident_rca` | 4 | 75.0% | 75.0% | 68.70 |
| `error_recovery` | 4 | 100.0% | 100.0% | 39.26 |

### Failed Attempts

- `eval-logql-03` (attempt 1): answer_gw_error_count: Final answer missing expected value ~4.0 (parsed: [5.0, 5.0, 5.0, 2026.0, 12.0, 20.0, 35.0, 20.0, 503.0, 500.0, 503.0, 504.0])
- `eval-rca-01` (attempt 1): answer_rca_entities: Answer missing required fact(s): ['checkout-7d9f8c-a1b2', 'OOMKilled', 'payments']; answer_rca_pool: Final answer missing expected value ~100.0 (parsed: [])
