# grafana/o11y-bench v1.1 — Multi-Trial `k=3` Comparison (54 Trials / Model)

Exact 18-task stratified slice (`k=3`, `54` trials per checkpoint), `--ctx 64k --kv auto`, `FERMION_CONV_CACHE_MAX_TOKENS=65536`, `--n-concurrent 2`, Wave 6 `ProxyConfig()` defaults + 25-chunk KB, zero-API-key deterministic `o11y_bench_local_judge`.

## Headline `k=3` Leaderboard (Sorted by Mean Reward)

| System | Adapter | Pass@1 (54t) | Pass^3 (3/3) | Pass@3 (>=1/3) | Mean Reward | Det Checks | Harbor Off. | 3/3 / Flaky / 0/3 | Avg Trial | Cached | Intra `pos=0` | 5xx | Exc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `O11y-1 Flash` *(cloud ref)* | — | 94.4% (51/54) | 83.3% (15/18) | — | 0.9773 *(0.9721 off.)* | 98.2% | 0.9721 | — | — | — | — | — | — |
| **Neutrino-2 + v7-rft-dpo s=0.35 + KV-Safe RAG** | 49.98 MB | **50.0% (27/54)** | **27.8% (5/18)** | **77.8% (14/18)** | **0.7595** | 85.2% | 0.089 | 5 / 9 / 4 | 141.1s (2.56×) | 704/704 | 1 | 0 | 2 |
| **Neutrino-2 + v8-rft-dpo s=0.50 + KV-Safe RAG** | 49.98 MB | **47.1% (24/51) *(3 err)*** | **33.3% (6/18)** | **55.6% (10/18)** | **0.7186** | 85.2% | 0.076 | 6 / 4 / 8 | 122.3s (2.95×) | 638/638 | 0 | 0 | 1 |
| **Neutrino-2 + v3-r32 s=0.50 + KV-Safe RAG** | 49.98 MB | **50.0% (26/52) *(2 err)*** | **33.3% (6/18)** | **66.7% (12/18)** | **0.6978** | 87.0% | 0.091 | 6 / 6 / 6 | 126.9s (2.85×) | 690/690 | 0 | 0 | 1 |

> **Key `k=3` Findings:**
> - **`v7-rft-dpo s=0.35 + KV-Safe RAG`** is the **#1 `k=3` Mean Reward (`0.7595`) and `Pass@3` (`77.8%`, `14/18`)** champion, beating `v3-r32` by **`+0.0617` Mean Reward** and cutting `0/3` hard failures from `6 → 4` (`prometheus_query` `+0.179`, `loki_query` `+0.179`, `investigation` `+0.078`, `dashboarding` `+0.039`).
> - **`v8-rft-dpo s=0.50 + KV-Safe RAG`** (Round 2, warm-started from `v7`, `L12..L23`) achieved **`0.7186` Mean Reward (`+0.0208` vs `v3`)**, **tied #1 `Pass^3` (`33.3%`, `6/18`)**, **lowest flakiness (`4` flaky vs `v7`'s `9` and `v3`'s `6`)**, **first local `33.3%` `Pass^3` on `prometheus_query`**, **#1 `tempo_query` (`0.838`)**, and **fastest `k=3` runtime (`122.3s/trial`, `2.95×`, `638/638` cached, `0` intra-task `pos=0`)**. Its lower `dashboarding` (`0.609` vs `0.726`) reflects `dashboard_extend` DPO turns (`3.5k–5.7k` tok) being filtered out at `max_seq=2560`.
> - **`v3-r32 s=0.50 + KV-Safe RAG`** tied #1 `Pass^3` (`33.3%`, `6/18`) and kept #1 `Det Checks` (`87.0%`) and `Harbor Official` (`0.091`).

## Category Breakdown (`Pass@1` / `Pass^3` / `Pass@3` / `Mean Reward`)

| Category | `v3-r32 s=0.50 + RAG` | `v7-rft-dpo s=0.35 + RAG` | `v8-rft-dpo s=0.50 + RAG` |
| --- | ---: | ---: | ---: |
| `dashboarding` | 33.3% / 33.3% / 33.3% / 0.687 | 22.2% / 0.0% / 33.3% / 0.726 | 11.1% / 0.0% / 33.3% / 0.609 |
| `grafana_api` | 100.0% / 100.0% / 100.0% / 1.000 | 100.0% / 100.0% / 100.0% / 1.000 | 100.0% / 100.0% / 100.0% / 1.000 |
| `investigation` | 55.6% / 33.3% / 66.7% / 0.698 | 55.6% / 33.3% / 66.7% / 0.776 | 33.3% / 33.3% / 33.3% / 0.699 |
| `loki_query` | 22.2% / 0.0% / 66.7% / 0.437 | 44.4% / 0.0% / 100.0% / 0.616 | 22.2% / 0.0% / 33.3% / 0.511 |
| `prometheus_query` | 11.1% / 0.0% / 33.3% / 0.551 | 22.2% / 0.0% / 66.7% / 0.730 | 33.3% / 33.3% / 33.3% / 0.657 |
| `tempo_query` | 66.7% / 33.3% / 100.0% / 0.821 | 55.6% / 33.3% / 100.0% / 0.709 | 66.7% / 33.3% / 100.0% / 0.838 |

## Per-Task Reliability Matrix (18 Tasks)

| Category | Task | `v3-r32` (pass/3, scores) | `v7-rft-dpo` (pass/3, scores) | `v8-rft-dpo` (pass/3, scores) |
| --- | --- | --- | --- | --- |
| `grafana_api` | `audit-service-overview-datasources` | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] |
| `grafana_api` | `audit-service-overview-variable` | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] |
| `investigation` | `cache-incident-blast-radius` | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] |
| `investigation` | `cache-refresh-lag-handoff` | `2/3` [0.400, 1.000, 1.000] | `2/3` [1.000, 1.000, 0.750] | `0/3` [0.400, 0.650, 0.650] |
| `investigation` | `cache-rollout-trigger-check` | `0/3` [0.294, 0.294, 0.294] | `0/3` [0.647, 0.294, 0.294] | `0/3` [0.647, 0.647, 0.294] |
| `prometheus_query` | `check-service-health` | `1/3` (1 err) [0.632, 0.421, 1.000] | `1/3` [0.421, 0.789, 1.000] | `3/3` [1.000, 1.000, 1.000] |
| `dashboarding` | `dashboard-add-cache-lag-panels` | `0/3` [0.000, 0.391, 0.391] | `0/3` [0.522, 0.522, 0.696] | `0/3` [0.000, 0.696, 0.522] |
| `dashboarding` | `dashboard-add-deployment-annotation` | `3/3` [1.000, 1.000, 1.000] | `2/3` [1.000, 0.391, 1.000] | `1/3` [0.391, 1.000, 0.391] |
| `dashboarding` | `dashboard-add-retry-backlog-panels` | `0/3` [0.800, 0.800, 0.800] | `0/3` [0.800, 0.800, 0.800] | `0/3` [0.880, 0.800, 0.800] |
| `loki_query` | `find-slow-requests` | `1/3` [0.267, 0.267, 1.000] | `1/3` [1.000, 0.267, 0.000] | `0/3` [0.267, 0.267, 0.267] |
| `tempo_query` | `find-slow-traces` | `1/3` [0.615, 1.000, 0.769] | `1/3` [0.769, 1.000, 0.615] | `1/3` [0.769, 1.000, 0.769] |
| `grafana_api` | `get-datasource-details` | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] |
| `tempo_query` | `list-services-traces` | `2/3` [1.000, 1.000, 0.000] | `1/3` [0.000, 0.000, 1.000] | `2/3` [1.000, 0.000, 1.000] |
| `loki_query` | `logql-cache-refresh-peak-lag` | `0/3` [0.222, 0.222, 0.222] | `2/3` [1.000, 0.222, 1.000] | `2/3` [1.000, 1.000, 0.222] |
| `loki_query` | `logql-deployment-rollout-events` | `1/3` [0.210, 1.000, 0.526] | `1/3` [0.526, 1.000, 0.526] | `0/3` [0.526, 0.526, 0.526] |
| `prometheus_query` | `promql-burn-rate-assessment` | `0/3` [0.247, 0.247, 0.247] | `1/3` [1.000, 0.624, 0.624] | `0/3` [0.247, 0.247, 0.247] |
| `prometheus_query` | `promql-cache-lag-vs-user-latency` | `0/3` (1 err) [0.833, 0.667, 0.667] | `0/3` [0.611, 0.667, 0.833] | `0/3` (3 err) [0.833, 0.833, 0.500] |
| `tempo_query` | `trace-error-analysis` | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] | `3/3` [1.000, 1.000, 1.000] |

## Harbor Exceptions

- **`v3-r32`:** `1` (`list-services-traces`: `NonZeroAgentExitCodeError`); judge `error_trials=2`.
- **`v7-rft-dpo`:** `2` (`list-services-traces` ×2: `NonZeroAgentExitCodeError`); judge `error_trials=0`.
- **`v8-rft-dpo`:** `1` (`list-services-traces`: `NonZeroAgentExitCodeError`); judge `error_trials=3` (`promql-cache-lag-vs-user-latency`).
