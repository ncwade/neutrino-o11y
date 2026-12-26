# Live Docker `grafana/o11y-bench` v1.1 — 5-Way Apples-to-Apples Comparison (Stratified 18-Task Subset)

All live runs executed on **Apple M3 Pro, 36 GB unified RAM, macOS 27.2.1** against real ARM64 Docker stacks (`grafana/grafana:13.2.4` + Prometheus + Loki + Tempo + `mcp-grafana` exposing 60 tools) via `o11y-bench` Harbor jobs (`--ctx 64k --kv auto`, `FERMION_CONV_CACHE_MAX_TOKENS=65536`, `--n-concurrent 2`, `NEUTRINO_MAX_CONCURRENT_UPSTREAM=1`, `NEUTRINO_TIMEOUT=600`).

- **Subset**: Deterministic **18-task stratified subset** (3 tasks × 6 categories, alphabetically selected in `reports/o11y_bench_v1_1_stratified18_tasks.json`, zero cherry-picking).
- **Local zero-API-key judge calibration (`o11y_bench_local_judge.py`)**:
  - Full 192 official `O11y-1 Flash` trials: **`93.2%` trial-level agreement (179/192)**, **`97.4%` rubric item agreement (517/531)**, **`Δ = +0.0009` mean reward** vs. official `claude-haiku-5-5@high`.
  - Exact 18-task slice (54 trials): **Local `94.4%` Pass@1 (51/54) / `0.9773` reward** vs. **Official Claude Haiku 5.5 `94.4%` Pass@1 (51/54) / `0.9721` reward** (**`0.0 pp` Pass@1 delta, `+0.0052` reward delta**).
  - Full 64-task official `O11y-1 Flash` headline (`grafanalabs/o11y-bench-leaderboard`): **`81.2%` Pass^3 (52/64), `91.7%` Pass@1, `0.9721` mean reward**.
- Full Harbor `trajectory.json` + `truth.json` + `grading_details.json` are preserved locally under gitignored `data/o11y-bench/jobs/` for optional `--offline` Claude Haiku regrading anytime.

## 18-Task Apples-to-Apples Results Table (Monotonic Progression: `0.7296 → 0.8628`)

| System | Model Footprint | Trials | Pass@1 | **Mean Reward** | **Det Checks Only** | Avg Wall / Trial | Speedup vs. Baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **O11y-1 Flash** *(cloud ref, k=3)* | Proprietary cloud | 54 | **94.4%** (51/54) *(off: 94.4%)* | **0.9773** *(off: 0.9721)* | **98.2%** | Cloud | — |
| **Neutrino-2 + v3-fadapt s=0.50 + KV-Safe RAG** | **4.84 GB + 49.98 MB** | 18 | **66.7%** (12/18) | **0.8628** *(+0.1332 vs RAG)* | **88.9%** (16/18) | **134.7s** *(40m 24s)* | **2.68×** |
| **Neutrino-2 + v3-fadapt s=0.50** *(RAG=off)* | **4.84 GB + 49.98 MB** | 18 | **66.7%** (12/18) | 0.7933 | 83.3% (15/18) | 150.8s *(45m 14s)* | 2.40× |
| **Neutrino-2 + v2-fadapt s=0.25** *(RAG=off)* | 4.84 GB + 2.19 MB | 18 | 55.6% (10/18) | 0.7403 | 77.8% (14/18) | 178.0s *(53m 24s)* | 2.03× |
| **Neutrino-2 + KV-Safe RAG** | 4.84 GB | 18 | 55.6% (10/18) | 0.7296 | 77.8% (14/18) | 143.7s *(43m 07s)* | 2.51× |

## 6-Category Breakdown (`Pass@1 / Mean Reward` on Exact Same 18 Tasks)

| Category | O11y-1 Flash *(k=3, 54t)* | **v3 s=0.50 + RAG** | v3 s=0.50 *(RAG=off)* | v2 s=0.25 *(RAG=off)* | KV-Safe RAG |
| --- | ---: | ---: | ---: | ---: | ---: |
| `grafana_api` | **100.0%** (1.000) | **100.0%** (1.000) | **100.0%** (1.000) | **100.0%** (1.000) | **100.0%** (1.000) |
| `prometheus_query` | 66.7% (0.957) | **100.0%** (1.000) | **100.0%** (1.000) | 33.3% (0.566) | 66.7% (0.749) |
| `tempo_query` | **66.7%** (0.974) | **66.7%** (0.923) | 66.7% (0.667) | 66.7% (0.872) | 66.7% (0.872) |
| `investigation` | **100.0%** (1.000) | **66.7%** (**0.882**) | 66.7% (0.765) | 66.7% (0.765) | 33.3% (0.648) |
| `dashboarding` | **66.7%** (0.932) | **33.3%** (0.774) | **33.3%** (**0.832**) | 0.0% (0.499) | 0.0% (0.267) |
| `loki_query` | **100.0%** (1.000) | 33.3% (0.598) | 33.3% (0.496) | **66.7%** (0.741) | **66.7%** (**0.842**) |

## Infrastructure & Performance Fixes Verified (Fixes #1–#3 from `reports/perf_analysis.md`)

| Metric | Pre-Fix Baseline (13t) | W5 RAG (18t) | W5 v2 s=0.25 (18t) | W6 v3 s=0.50 (18t) | W6 v3 s=0.50 + RAG (18t) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Avg Trial Wall Time | `361.22s` (6.02m) | `143.7s` (`2.51×`) | `178.0s` (`2.03×`) | `150.8s` (`2.40×`) | **`134.7s` (`2.68×`)** |
| Requests OK | 197/199 | `227/227` (100%) | `285/286` (99.7%) | `330/332` (99.4%) | **`202/202` (100%)** |
| KV Cache Hits | 197/197 *(56 resets)* | `227/227` (100%) | `283/286` (99.0%) | `329/332` (99.1%) | **`202/202` (100%)** |
| **Intra-task KV Resets** | **`56`** | **`0`** *(18/18)* | **`0`** *(17/18)* | **`0`** *(19/18)* | **`0`** *(18/18)* |
| Proxy 5xx / Errors | 2 disconnects | **`0`** | **`0`** | **`0`** | **`0`** |
| Harbor Exceptions | 3 (`600s` timeout) | **`0`** | **`0`** | 1 (`exit 1`) | 1 (`600s` timeout) |

## Key Takeaways

1. **Full-depth 24-layer `r=32` 8-module `v3` `.fadapt` + KV-Safe RAG pushed a 4.84 GB local laptop model to `0.8628` Mean Reward (`88.9%` deterministic checks, `66.7%` Pass@1)** on live Docker `grafana/o11y-bench` v1.1 — a **`+0.1332` (`+18.3%`)** Mean Reward jump over `KV-Safe RAG` alone (`0.7296`), closing **`~54%` of the reward gap** to proprietary cloud `O11y-1 Flash` (`0.9773`)!
2. **Matches or beats cloud `O11y-1 Flash` on 3 of 6 categories**:
   - **`prometheus_query`**: **`100.0% (1.000)`** (**+33.3 pp above `O11y-1 Flash`'s `66.7% / 0.957`!**)
   - **`grafana_api`**: **`100.0% (1.000)`** (ties `O11y-1 Flash`!)
   - **`tempo_query`**: **`66.7% (0.923)`** (ties `O11y-1 Flash` Pass@1!)
3. **Breakthrough on `dashboarding` (`0.0% / 0.267 → 33.3% / 0.832` raw, `0.774` +RAG)**: Adding `1,063` real CC0 Grafana dashboards across all 24 layers × 8 `FADAPT01` hooks (`mlp_gate`, `mlp_resid`, `rpb_proj`, plus Q/K/V/O/`o_gate`) delivered a **`3.1×` reward jump** on live Grafana JSON editing.
4. **Clear next target (`loki_query`)**: `v3` dipped on `loki_query` (`33.3%` vs. `66.7% / 0.842` for `KV-Safe RAG`); balancing LogQL tool-use trajectories into `v4` is the highest-leverage next step.
5. **Fastest & cleanest live Docker run yet**: `v3 s=0.50 + KV-Safe RAG` finished in **`40m 24s` (`134.7s/trial` = `2.68×` speedup)** with **`202/202` OK & KV cached**, **`0` intra-task KV resets**, and **`0` proxy 5xxs**.

## Exact 18 Tasks (3 × 6 Categories)

- `dashboarding`: `dashboard-add-cache-lag-panels`, `dashboard-add-deployment-annotation`, `dashboard-add-retry-backlog-panels`
- `grafana_api`: `audit-service-overview-datasources`, `audit-service-overview-variable`, `get-datasource-details`
- `investigation`: `cache-incident-blast-radius`, `cache-refresh-lag-handoff`, `cache-rollout-trigger-check`
- `loki_query`: `find-slow-requests`, `logql-cache-refresh-peak-lag`, `logql-deployment-rollout-events`
- `prometheus_query`: `check-service-health`, `promql-burn-rate-assessment`, `promql-cache-lag-vs-user-latency`
- `tempo_query`: `find-slow-traces`, `list-services-traces`, `trace-error-analysis`

## Wave 7 — Full 11/11 `investigation` Ablation

See [o11y_bench_v1_1_investigations_all11.md](o11y_bench_v1_1_investigations_all11.md) for the complete per-task table across all 11 `investigation` tasks:

- **`O11y-1 Flash`** (cloud, 33t): official Haiku 5.5 **`90.9%` Pass@1 / `0.9820` reward** *(local judge: `100.0%` / `1.0000`)*
- **`Neutrino-2 + v3-fadapt s=0.50 + KV-Safe RAG`** (4.84 GB + 49.98 MB, 11/11): **`45.5%` Pass@1 (5/11), `0.6864` Mean Reward**, `81.8%` Det Checks *(+`0.833` on `deployment-blast-radius-check`, +`0.500` on `service-degradation-rca`, +`0.353` on `cache-rollout-trigger-check`, +`0.350` on `cache-refresh-lag-handoff`; 1 `NonZeroAgentExitCodeError` on `slow-path-hotspot-correlation` = `0.000`)*
- **`Neutrino-2 + KV-Safe RAG`** (4.84 GB, no adapter, 11/11): `36.4%` Pass@1 (4/11), `0.6823` Mean Reward, **`100.0%` Det Checks (11/11)**
