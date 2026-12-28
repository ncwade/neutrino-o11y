# grafana/o11y-bench v1.1 — Multi-Trial `k=3` Comparison (54 Trials / Model)

Exact 18-task stratified slice (`k=3`, `54` trials per checkpoint), `--ctx 64k --kv auto`, `FERMION_CONV_CACHE_MAX_TOKENS=65536`, `--n-concurrent 2`, Wave 6 `ProxyConfig()` defaults + 25-chunk KB (Stage 15A adds `compact_tempo_metrics=True`, `max_tool_chars=48000`, `temperature_override=0.1`).

## Headline `k=3` Leaderboard (Sorted by Mean Reward)

| System | Adapter | Pass@1 (54t) | Pass^3 (3/3) | Pass@3 (>=1/3) | Mean Reward | Det Checks | Harbor Off. | 3/3 / Flaky / 0/3 | Avg Trial | Cached | Intra `pos=0` | 5xx | Exc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `O11y-1 Flash` *(cloud ref)* | — | 94.4% (51/54) | 83.3% (15/18) | — | 0.9773 *(0.9721 off.)* | 98.2% | 0.9721 | — | — | — | — | — | — |
| **Neutrino-2 + v7-rft-dpo s=0.35 + KV-Safe RAG** | 49.98 MB | **50.0% (27/54)** | **27.8% (5/18)** | **77.8% (14/18)** | **0.7595** | 85.2% | 0.089 | 5 / 9 / 4 | 141.1s (2.56×) | 704/704 | 1 | 0 | 2 |
| **Neutrino-2 + v8-rft-dpo s=0.50 + KV-Safe RAG** | 49.98 MB | **47.1% (24/51) *(3 err)*** | **33.3% (6/18)** | **55.6% (10/18)** | **0.7186** | 85.2% | 0.076 | 6 / 4 / 8 | 122.3s (2.95×) | 638/638 | 0 | 0 | 1 |
| **Neutrino-2 + v7-rft-dpo s=0.35 + GW15A (t=0.1)** | 49.98 MB | **50.9% (27/53) *(1 err)*** | **33.3% (6/18)** | **66.7% (12/18)** | **0.7001** | 81.5% | 0.061 | 6 / 6 / 6 | 132.5s (2.73×) | 834/834 | 0 | 0 | 3 |
| **Neutrino-2 + v3-r32 s=0.50 + KV-Safe RAG** | 49.98 MB | **50.0% (26/52) *(2 err)*** | **33.3% (6/18)** | **66.7% (12/18)** | **0.6978** | 87.0% | 0.091 | 6 / 6 / 6 | 126.9s (2.85×) | 690/690 | 0 | 0 | 1 |

> **Stage 15A Findings (`compact_tempo_metrics=True`, `-92.5%` on `query_tempo_metrics`):**
> - **`ContextWindowExceededError` eliminated:** `0` context overflows across ALL `72` Stage 15A trials (`18` `k=1` + `54` `k=3`). `list-services-traces` jumped from `1/3` (`2` ctx crashes) to **`1/1` (`k=1`) and `2/3` (`k=3`)**.
> - **`temp=0.1` tradeoff:** Raised `v7` **`Pass@1` (`50.0% → 50.9%`, #1 local `k=3`!)**, **`Pass^3` (`27.8% → 33.3%`, ties #1!)**, and **`prometheus_query` (`0.730 → 0.800`, `33.3%` `Pass^3`, #1 local!)**, while triggering greedy loops (`1` `MAX_AGENT_STEPS=50` + `2` `AgentTimeoutError`) and lowering `loki_query` (`0.616 → 0.361`) and `dashboarding` (`0.726 → 0.548`). **`v7-rft-dpo` at default temp remains #1 `k=3` Mean Reward (`0.7595`) and `Pass@3` (`77.8%`)** — Stage 15B `v9` should use `compact_tempo_metrics=True` + **default temperature**.
> - **Stage 15A `k=1` sanity (`t=0.1`, `18t`)**: `52.9% (9/17)` Pass@1, **`0.7659` Mean Reward**, **`88.9%` Det Checks**, **`0.100` Harbor off.**, **`0` exc**, `119.2s/t` (`3.03×`), `tempo_query 100%`, `investigation 66.7% (0.882)`, `dashboarding 33.3% (0.774)`.

## Category Breakdown (`Pass@1` / `Pass^3` / `Pass@3` / `Mean Reward`)

| Category | `v7_rft_dpo_s035_rag_k3` | `v8_rft_dpo_s050_rag_k3` | `v7_rft_dpo_s035_gw15a_t01_k3` | `v3_r32_s050_rag_k3` |
| --- | ---: | ---: | ---: | ---: |
| `dashboarding` | 22.2% / 0.0% / 33.3% / 0.726 | 11.1% / 0.0% / 33.3% / 0.609 | 22.2% / 0.0% / 33.3% / 0.548 | 33.3% / 33.3% / 33.3% / 0.687 |
| `grafana_api` | 100.0% / 100.0% / 100.0% / 1.000 | 100.0% / 100.0% / 100.0% / 1.000 | 100.0% / 100.0% / 100.0% / 1.000 | 100.0% / 100.0% / 100.0% / 1.000 |
| `investigation` | 55.6% / 33.3% / 66.7% / 0.776 | 33.3% / 33.3% / 33.3% / 0.699 | 55.6% / 33.3% / 66.7% / 0.776 | 55.6% / 33.3% / 66.7% / 0.698 |
| `loki_query` | 44.4% / 0.0% / 100.0% / 0.616 | 22.2% / 0.0% / 33.3% / 0.511 | 11.1% / 0.0% / 33.3% / 0.361 | 22.2% / 0.0% / 66.7% / 0.437 |
| `prometheus_query` | 22.2% / 0.0% / 66.7% / 0.730 | 33.3% / 33.3% / 33.3% / 0.657 | 55.6% / 33.3% / 100.0% / 0.800 | 11.1% / 0.0% / 33.3% / 0.551 |
| `tempo_query` | 55.6% / 33.3% / 100.0% / 0.709 | 66.7% / 33.3% / 100.0% / 0.838 | 55.6% / 33.3% / 66.7% / 0.692 | 66.7% / 33.3% / 100.0% / 0.821 |

## Per-Task Reliability Matrix (18 Tasks)

| Category | Task | `v7_rft_dpo_s035_rag_k3` | `v8_rft_dpo_s050_rag_k3` | `v7_rft_dpo_s035_gw15a_t01_k3` | `v3_r32_s050_rag_k3` |
| --- | --- | --- | --- | --- | --- |
| `grafana_api` | `audit-service-overview-datasources` | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] |
| `grafana_api` | `audit-service-overview-variable` | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] |
| `investigation` | `cache-incident-blast-radius` | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] |
| `investigation` | `cache-refresh-lag-handoff` | `2/3` [1.000, 1.000, 0.750] | `0/3` [0.400, 0.650, 0.650] | `2/3` [0.400, 1.000, 1.000] | `2/3` [0.400, 1.000, 1.000] |
| `investigation` | `cache-rollout-trigger-check` | `0/3` [0.647, 0.294, 0.294] | `0/3` [0.647, 0.647, 0.294] | `0/3` [0.647, 0.647, 0.294] | `0/3` [0.294, 0.294, 0.294] |
| `prometheus_query` | `check-service-health` | `1/3` [0.421, 0.789, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `1/3` (1 err) [0.632, 0.421, 1.000] |
| `dashboarding` | `dashboard-add-cache-lag-panels` | `0/3` [0.522, 0.522, 0.696] | `0/3` [0.000, 0.696, 0.522] | `0/3` [0.696, 0.522, 0.522] | `0/3` [0.000, 0.391, 0.391] |
| `dashboarding` | `dashboard-add-deployment-annotation` | `2/3` [1.000, 0.391, 1.000] | `1/3` [0.391, 1.000, 0.391] | `2/3` [1.000, 0.391, 1.000] | `3/3` [1.000, 1.000, 1.000] |
| `dashboarding` | `dashboard-add-retry-backlog-panels` | `0/3` [0.800, 0.800, 0.800] | `0/3` [0.880, 0.800, 0.800] | `0/3` [0.000, 0.000, 0.800] | `0/3` [0.800, 0.800, 0.800] |
| `loki_query` | `find-slow-requests` | `1/3` [1.000, 0.267, 0.000] | `0/3` [0.267, 0.267, 0.267] | `0/3` [0.267, 0.267, 0.000] | `1/3` [0.267, 0.267, 1.000] |
| `tempo_query` | `find-slow-traces` | `1/3` [0.769, 1.000, 0.615] | `1/3` [0.769, 1.000, 0.769] | `0/3` [0.615, 0.000, 0.615] | `1/3` [0.615, 1.000, 0.769] |
| `grafana_api` | `get-datasource-details` | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] |
| `tempo_query` | `list-services-traces` | `1/3` [0.000, 0.000, 1.000] | `2/3` [1.000, 0.000, 1.000] | `2/3` [1.000, 0.000, 1.000] | `2/3` [1.000, 1.000, 0.000] |
| `loki_query` | `logql-cache-refresh-peak-lag` | `2/3` [1.000, 0.222, 1.000] | `2/3` [1.000, 1.000, 0.222] | `0/3` [0.222, 0.222, 0.222] | `0/3` [0.222, 0.222, 0.222] |
| `loki_query` | `logql-deployment-rollout-events` | `1/3` [0.526, 1.000, 0.526] | `0/3` [0.526, 0.526, 0.526] | `1/3` [1.000, 0.526, 0.526] | `1/3` [0.210, 1.000, 0.526] |
| `prometheus_query` | `promql-burn-rate-assessment` | `1/3` [1.000, 0.624, 0.624] | `0/3` [0.247, 0.247, 0.247] | `1/3` [1.000, 0.247, 0.624] | `0/3` [0.247, 0.247, 0.247] |
| `prometheus_query` | `promql-cache-lag-vs-user-latency` | `0/3` [0.611, 0.667, 0.833] | `0/3` (3 err) [0.833, 0.833, 0.500] | `1/3` (1 err) [0.500, 0.833, 1.000] | `0/3` (1 err) [0.833, 0.667, 0.667] |
| `tempo_query` | `trace-error-analysis` | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] |

## Harbor Exceptions

- **`v7_rft_dpo_s035_rag_k3`:** `2` (`list-services-traces__bDWS48p` (NonZeroAgentExitCodeError), `list-services-traces__cf8zvmN` (NonZeroAgentExitCodeError)); judge `error_trials=0`.
- **`v8_rft_dpo_s050_rag_k3`:** `1` (`list-services-traces__ZteywcX` (NonZeroAgentExitCodeError)); judge `error_trials=3`.
- **`v7_rft_dpo_s035_gw15a_t01_k3`:** `3` (`find-slow-requests__y2GrXUU` (AgentTimeoutError), `find-slow-traces__8DVWqh8` (AgentTimeoutError), `list-services-traces__hc5ZKY2` (NonZeroAgentExitCodeError)); judge `error_trials=1`.
- **`v3_r32_s050_rag_k3`:** `1` (`list-services-traces__ptCYvN3` (NonZeroAgentExitCodeError)); judge `error_trials=2`.
