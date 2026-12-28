# grafana/o11y-bench v1.1 — Multi-Trial `k=3` Comparison (54 Trials / Model)

Exact 18-task stratified slice (`k=3`, `54` trials per checkpoint), `--ctx 64k --kv auto`, `FERMION_CONV_CACHE_MAX_TOKENS=65536`, `--n-concurrent 2`, Wave 6 `ProxyConfig()` defaults + 25-chunk KB, zero-API-key deterministic `o11y_bench_local_judge`.

## Headline Comparison

| System | Adapter | Pass@1 (54t) | Pass^3 (3/3) | Pass@3 (>=1/3) | Mean Reward | Det Checks | Harbor Official | 3/3 / Flaky / 0/3 | Avg Trial | Cached | Intra-Task `pos=0` | 5xx | Exc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `O11y-1 Flash` *(cloud ref)* | — | 94.4% (51/54) | 83.3% (15/18) | — | 0.9773 *(0.9721 off.)* | 98.2% | 0.9721 | — | — | — | — | — | — |
| **Neutrino-2 + v7-rft-dpo s=0.35 + KV-Safe RAG** | 49.98 MB | **50.0% (27/54)** | **27.8% (5/18)** | **77.8% (14/18)** | **0.7595** | 85.2% | 0.089 | 5 / 9 / 4 | 141.1s (2.56×) | 704/704 | 1 | 0 | 2 |
| **Neutrino-2 + v3-r32 s=0.50 + KV-Safe RAG** | 49.98 MB | **50.0% (26/52) *(2 err)*** | **33.3% (6/18)** | **66.7% (12/18)** | **0.6978** | 87.0% | 0.091 | 6 / 6 / 6 | 126.9s (2.85×) | 690/690 | 0 | 0 | 1 |

> **Key `k=3` Finding:** Single-trial `k=1` showed wide variance (`v3`: `0.8628` vs `v7`: `0.8249`). Over 54 trials each (`k=3`), **`v7-rft-dpo s=0.35 + KV-Safe RAG` beats `v3-r32 s=0.50 + KV-Safe RAG` by `+0.0617` Mean Reward (`0.7595` vs `0.6978`) and `+11.1 pp` `Pass@3` (`77.8%` vs `66.7%`)**, driven by huge gains on `prometheus_query` (`0.730` vs `0.551`), `loki_query` (`0.616` vs `0.437`), `investigation` (`0.776` vs `0.698`), and `dashboarding` (`0.726` vs `0.687`). `v3-r32` retains a slight edge in `Pass^3` (`33.3%` vs `27.8%`), `Det Checks` (`87.0%` vs `85.2%`), and `tempo_query` (`0.821` vs `0.709`).

## Category Breakdown (`Pass@1` / `Pass^3` / `Pass@3` / `Mean Reward`)

| Category | `v3-r32 s=0.50 + RAG` | `v7-rft-dpo s=0.35 + RAG` | Reward Δ (`v7 − v3`) |
| --- | ---: | ---: | ---: |
| `dashboarding` | 33.3% / 33.3% / 33.3% / 0.687 | 22.2% / 0.0% / 33.3% / 0.726 | `+0.039` |
| `grafana_api` | 100.0% / 100.0% / 100.0% / 1.000 | 100.0% / 100.0% / 100.0% / 1.000 | `+0.000` |
| `investigation` | 55.6% / 33.3% / 66.7% / 0.698 | 55.6% / 33.3% / 66.7% / 0.776 | `+0.078` |
| `loki_query` | 22.2% / 0.0% / 66.7% / 0.437 | 44.4% / 0.0% / 100.0% / 0.616 | `+0.178` |
| `prometheus_query` | 11.1% / 0.0% / 33.3% / 0.551 | 22.2% / 0.0% / 66.7% / 0.730 | `+0.179` |
| `tempo_query` | 66.7% / 33.3% / 100.0% / 0.821 | 55.6% / 33.3% / 100.0% / 0.709 | `-0.111` |

## Per-Task Reliability Matrix (18 Tasks)

| Category | Task | `v3-r32` (pass/3, scores) | `v7-rft-dpo` (pass/3, scores) |
| --- | --- | --- | --- |
| `grafana_api` | `audit-service-overview-datasources` | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] |
| `grafana_api` | `audit-service-overview-variable` | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] |
| `investigation` | `cache-incident-blast-radius` | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] |
| `investigation` | `cache-refresh-lag-handoff` | `2/3` [0.400, 1.000, 1.000] | `2/3` [1.000, 1.000, 0.750] |
| `investigation` | `cache-rollout-trigger-check` | `0/3` [0.294, 0.294, 0.294] | `0/3` [0.647, 0.294, 0.294] |
| `prometheus_query` | `check-service-health` | `1/3` (1 err) [0.632, 0.421, 1.000] | `1/3` [0.421, 0.789, 1.000] |
| `dashboarding` | `dashboard-add-cache-lag-panels` | `0/3` [0.000, 0.391, 0.391] | `0/3` [0.522, 0.522, 0.696] |
| `dashboarding` | `dashboard-add-deployment-annotation` | `3/3` [1.000, 1.000, 1.000] | `2/3` [1.000, 0.391, 1.000] |
| `dashboarding` | `dashboard-add-retry-backlog-panels` | `0/3` [0.800, 0.800, 0.800] | `0/3` [0.800, 0.800, 0.800] |
| `loki_query` | `find-slow-requests` | `1/3` [0.267, 0.267, 1.000] | `1/3` [1.000, 0.267, 0.000] |
| `tempo_query` | `find-slow-traces` | `1/3` [0.615, 1.000, 0.769] | `1/3` [0.769, 1.000, 0.615] |
| `grafana_api` | `get-datasource-details` | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] |
| `tempo_query` | `list-services-traces` | `2/3` [1.000, 1.000, 0.000] | `1/3` [0.000, 0.000, 1.000] |
| `loki_query` | `logql-cache-refresh-peak-lag` | `0/3` [0.222, 0.222, 0.222] | `2/3` [1.000, 0.222, 1.000] |
| `loki_query` | `logql-deployment-rollout-events` | `1/3` [0.210, 1.000, 0.526] | `1/3` [0.526, 1.000, 0.526] |
| `prometheus_query` | `promql-burn-rate-assessment` | `0/3` [0.247, 0.247, 0.247] | `1/3` [1.000, 0.624, 0.624] |
| `prometheus_query` | `promql-cache-lag-vs-user-latency` | `0/3` (1 err) [0.833, 0.667, 0.667] | `0/3` [0.611, 0.667, 0.833] |
| `tempo_query` | `trace-error-analysis` | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] |

## Harbor Exceptions

- **`v3-r32`:** `1` (`list-services-traces`: `NonZeroAgentExitCodeError`); judge `error_trials=2` (`check-service-health`, `promql-cache-lag-vs-user-latency`).
- **`v7-rft-dpo`:** `2` (`list-services-traces` ×2: `NonZeroAgentExitCodeError`); judge `error_trials=0`.
