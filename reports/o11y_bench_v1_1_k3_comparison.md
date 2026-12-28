# grafana/o11y-bench v1.1 — Multi-Trial `k=3` Comparison (54 Trials / Model)

Exact 18-task stratified slice (`k=3`, `54` trials per checkpoint), `--ctx 64k --kv auto`, `FERMION_CONV_CACHE_MAX_TOKENS=65536`, `--n-concurrent 2`, 25-chunk KB. Stage 15A/15B add `compact_tempo_metrics=True` (`-92.5%`) and `max_tool_chars=48000` (`v9` uses default temperature; `v7+GW15A` tested `temperature_override=0.1`).

## Headline `k=3` Leaderboard (Sorted by Mean Reward)

| System | Adapter | Pass@1 (54t) | Pass^3 (3/3) | Pass@3 (>=1/3) | Mean Reward | Det Checks | Harbor Off. | 3/3 / Flaky / 0/3 | Avg Trial | Cached | Intra `pos=0` | 5xx | Exc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `O11y-1 Flash` *(cloud ref)* | — | 94.4% (51/54) | 83.3% (15/18) | — | 0.9773 *(0.9721 off.)* | 98.2% | 0.9721 | — | — | — | — | — | — |
| **Neutrino-2 + v9-rft-dpo s=0.25 + GW15A** | 49.98 MB | **54.9% (28/51) *(3 err)*** | **33.3% (6/18)** | **66.7% (12/18)** | **0.7979** | 79.6% | 0.070 | 6 / 6 / 6 | 129.2s (2.80×) | 603/603 | 1 | 0 | 0 |
| **Neutrino-2 + v7-rft-dpo s=0.35 + KV-Safe RAG** | 49.98 MB | **50.0% (27/54)** | **27.8% (5/18)** | **77.8% (14/18)** | **0.7595** | 85.2% | 0.089 | 5 / 9 / 4 | 141.1s (2.56×) | 704/704 | 1 | 0 | 2 |
| **Neutrino-2 + v8-rft-dpo s=0.50 + KV-Safe RAG** | 49.98 MB | **47.1% (24/51) *(3 err)*** | **33.3% (6/18)** | **55.6% (10/18)** | **0.7186** | 85.2% | 0.076 | 6 / 4 / 8 | 122.3s (2.95×) | 638/638 | 0 | 0 | 1 |
| **Neutrino-2 + v7-rft-dpo s=0.35 + GW15A (t=0.1)** | 49.98 MB | **50.9% (27/53) *(1 err)*** | **33.3% (6/18)** | **66.7% (12/18)** | **0.7001** | 81.5% | 0.061 | 6 / 6 / 6 | 132.5s (2.73×) | 834/834 | 0 | 0 | 3 |
| **Neutrino-2 + v3-r32 s=0.50 + KV-Safe RAG** | 49.98 MB | **50.0% (26/52) *(2 err)*** | **33.3% (6/18)** | **66.7% (12/18)** | **0.6978** | 87.0% | 0.091 | 6 / 6 / 6 | 126.9s (2.85×) | 690/690 | 0 | 0 | 1 |

> **Wave 15 `k=3` Champion — `Neutrino-2 + v9-rft-dpo s=0.25 + GW15A` (`49.98 MB`, default temp):**
> - **ALL-TIME #1 `k=3` Mean Reward (`0.7979`, `+0.0384` vs `v7`, `+0.0793` vs `v8`, `+0.1001` vs `v3`!!)**
> - **ALL-TIME #1 `k=3` Pass@1 (`54.9%`, `28/51`, `+4.9 pp` vs `v7` & `v3`!)**
> - **Ties #1 `Pass^3` (`33.3%`, `6/18`)**
> - **FIRST-EVER `54`-trial `k=3` run with `0` Harbor exceptions (`list-services-traces 3/3 [1.0]`, `603/603` cached, `0` `proxy_5xx`, `1` intra-task `pos=0`)!**
> - **Shattered `loki_query`: `77.8%` Pass@1 / `33.3%` Pass^3 / `0.866` Mean Reward** (`logql-cache-refresh-peak-lag` **`3/3 [1.0]`!** — `+0.250` vs `v7`, `+0.429` vs `v3`) and hit **#1 `tempo_query` (`0.847`)**!

## Category Breakdown (`Pass@1` / `Pass^3` / `Pass@3` / `Mean Reward`)

| Category | `v9_rft_dpo_s025_gw15a_rag_k3` | `v7_rft_dpo_s035_rag_k3` | `v8_rft_dpo_s050_rag_k3` | `v7_rft_dpo_s035_gw15a_t01_k3` | `v3_r32_s050_rag_k3` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dashboarding` | 11.1% / 0.0% / 33.3% / 0.576 | 22.2% / 0.0% / 33.3% / 0.726 | 11.1% / 0.0% / 33.3% / 0.609 | 22.2% / 0.0% / 33.3% / 0.548 | 33.3% / 33.3% / 33.3% / 0.687 |
| `grafana_api` | 100.0% / 100.0% / 100.0% / 1.000 | 100.0% / 100.0% / 100.0% / 1.000 | 100.0% / 100.0% / 100.0% / 1.000 | 100.0% / 100.0% / 100.0% / 1.000 | 100.0% / 100.0% / 100.0% / 1.000 |
| `investigation` | 55.6% / 33.3% / 66.7% / 0.772 | 55.6% / 33.3% / 66.7% / 0.776 | 33.3% / 33.3% / 33.3% / 0.699 | 55.6% / 33.3% / 66.7% / 0.776 | 55.6% / 33.3% / 66.7% / 0.698 |
| `loki_query` | 77.8% / 33.3% / 100.0% / 0.866 | 44.4% / 0.0% / 100.0% / 0.616 | 22.2% / 0.0% / 33.3% / 0.511 | 11.1% / 0.0% / 33.3% / 0.361 | 22.2% / 0.0% / 66.7% / 0.437 |
| `prometheus_query` | 11.1% / 0.0% / 33.3% / 0.671 | 22.2% / 0.0% / 66.7% / 0.730 | 33.3% / 33.3% / 33.3% / 0.657 | 55.6% / 33.3% / 100.0% / 0.800 | 11.1% / 0.0% / 33.3% / 0.551 |
| `tempo_query` | 55.6% / 33.3% / 66.7% / 0.847 | 55.6% / 33.3% / 100.0% / 0.709 | 66.7% / 33.3% / 100.0% / 0.838 | 55.6% / 33.3% / 66.7% / 0.692 | 66.7% / 33.3% / 100.0% / 0.821 |

## Per-Task Reliability Matrix (18 Tasks)

| Category | Task | `v9_rft_dpo_s025_gw15a_rag_k3` | `v7_rft_dpo_s035_rag_k3` | `v8_rft_dpo_s050_rag_k3` | `v7_rft_dpo_s035_gw15a_t01_k3` | `v3_r32_s050_rag_k3` |
| --- | --- | --- | --- | --- | --- | --- |
| `grafana_api` | `audit-service-overview-datasources` | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] |
| `grafana_api` | `audit-service-overview-variable` | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] |
| `investigation` | `cache-incident-blast-radius` | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] |
| `investigation` | `cache-refresh-lag-handoff` | `2/3` [1.000, 0.650, 1.000] | `2/3` [1.000, 1.000, 0.750] | `0/3` [0.400, 0.650, 0.650] | `2/3` [0.400, 1.000, 1.000] | `2/3` [0.400, 1.000, 1.000] |
| `investigation` | `cache-rollout-trigger-check` | `0/3` [0.647, 0.647, 0.000] | `0/3` [0.647, 0.294, 0.294] | `0/3` [0.647, 0.647, 0.294] | `0/3` [0.647, 0.647, 0.294] | `0/3` [0.294, 0.294, 0.294] |
| `prometheus_query` | `check-service-health` | `1/3` (2 err) [0.421, 1.000, 0.632] | `1/3` [0.421, 0.789, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `1/3` (1 err) [0.632, 0.421, 1.000] |
| `dashboarding` | `dashboard-add-cache-lag-panels` | `0/3` [0.000, 0.696, 0.696] | `0/3` [0.522, 0.522, 0.696] | `0/3` [0.000, 0.696, 0.522] | `0/3` [0.696, 0.522, 0.522] | `0/3` [0.000, 0.391, 0.391] |
| `dashboarding` | `dashboard-add-deployment-annotation` | `1/3` [0.000, 0.391, 1.000] | `2/3` [1.000, 0.391, 1.000] | `1/3` [0.391, 1.000, 0.391] | `2/3` [1.000, 0.391, 1.000] | `3/3` [1.000, 1.000, 1.000] |
| `dashboarding` | `dashboard-add-retry-backlog-panels` | `0/3` [0.800, 0.800, 0.800] | `0/3` [0.800, 0.800, 0.800] | `0/3` [0.880, 0.800, 0.800] | `0/3` [0.000, 0.000, 0.800] | `0/3` [0.800, 0.800, 0.800] |
| `loki_query` | `find-slow-requests` | `2/3` [1.000, 1.000, 0.267] | `1/3` [1.000, 0.267, 0.000] | `0/3` [0.267, 0.267, 0.267] | `0/3` [0.267, 0.267, 0.000] | `1/3` [0.267, 0.267, 1.000] |
| `tempo_query` | `find-slow-traces` | `0/3` [0.769, 0.615, 0.615] | `1/3` [0.769, 1.000, 0.615] | `1/3` [0.769, 1.000, 0.769] | `0/3` [0.615, 0.000, 0.615] | `1/3` [0.615, 1.000, 0.769] |
| `grafana_api` | `get-datasource-details` | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] |
| `tempo_query` | `list-services-traces` | `3/3` [1.000, 1.000, 1.000] | `1/3` [0.000, 0.000, 1.000] | `2/3` [1.000, 0.000, 1.000] | `2/3` [1.000, 0.000, 1.000] | `2/3` [1.000, 1.000, 0.000] |
| `loki_query` | `logql-cache-refresh-peak-lag` | `3/3` [1.000, 1.000, 1.000] | `2/3` [1.000, 0.222, 1.000] | `2/3` [1.000, 1.000, 0.222] | `0/3` [0.222, 0.222, 0.222] | `0/3` [0.222, 0.222, 0.222] |
| `loki_query` | `logql-deployment-rollout-events` | `2/3` [0.526, 1.000, 1.000] | `1/3` [0.526, 1.000, 0.526] | `0/3` [0.526, 0.526, 0.526] | `1/3` [1.000, 0.526, 0.526] | `1/3` [0.210, 1.000, 0.526] |
| `prometheus_query` | `promql-burn-rate-assessment` | `0/3` [0.624, 0.624, 0.624] | `1/3` [1.000, 0.624, 0.624] | `0/3` [0.247, 0.247, 0.247] | `1/3` [1.000, 0.247, 0.624] | `0/3` [0.247, 0.247, 0.247] |
| `prometheus_query` | `promql-cache-lag-vs-user-latency` | `0/3` (1 err) [0.833, 0.667, 0.611] | `0/3` [0.611, 0.667, 0.833] | `0/3` (3 err) [0.833, 0.833, 0.500] | `1/3` (1 err) [0.500, 0.833, 1.000] | `0/3` (1 err) [0.833, 0.667, 0.667] |
| `tempo_query` | `trace-error-analysis` | `2/3` [0.625, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] |

## Harbor Exceptions

- **`v9_rft_dpo_s025_gw15a_rag_k3`:** `0` (none); judge `error_trials=3`.
- **`v7_rft_dpo_s035_rag_k3`:** `2` (`list-services-traces__bDWS48p` (NonZeroAgentExitCodeError), `list-services-traces__cf8zvmN` (NonZeroAgentExitCodeError)); judge `error_trials=0`.
- **`v8_rft_dpo_s050_rag_k3`:** `1` (`list-services-traces__ZteywcX` (NonZeroAgentExitCodeError)); judge `error_trials=3`.
- **`v7_rft_dpo_s035_gw15a_t01_k3`:** `3` (`find-slow-requests__y2GrXUU` (AgentTimeoutError), `find-slow-traces__8DVWqh8` (AgentTimeoutError), `list-services-traces__hc5ZKY2` (NonZeroAgentExitCodeError)); judge `error_trials=1`.
- **`v3_r32_s050_rag_k3`:** `1` (`list-services-traces__ptCYvN3` (NonZeroAgentExitCodeError)); judge `error_trials=2`.
