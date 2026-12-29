# grafana/o11y-bench v1.1 — Apples-to-Apples Comparison

| Run | Tasks | Trials | Pass@1 | Pass^k | Mean Reward | Det Checks Only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **O11y-1 Flash (18-task slice, k=3)** | 18 | 54 | 94.4% (51/54) | 83.3% (15/18, k=3) | 0.9773 | 98.2% |
| **Neutrino-2 + v3-fadapt s=0.50 + KV-Safe RAG (4.84 GB + 50 MB)** | 18 | 18 | 66.7% (12/18) | 66.7% (12/18, k=1) | 0.8628 | 88.9% |
| **Neutrino-2 + v4-r128 s=0.20 + KV-Safe RAG (4.84 GB + 200 MB)** | 18 | 18 | 66.7% (12/18) | 66.7% (12/18, k=1) | 0.8298 | 88.9% |
| **Neutrino-2 + v7-rft-dpo s=0.35 + KV-Safe RAG (4.84 GB + 50 MB)** | 18 | 18 | 66.7% (12/18) | 66.7% (12/18, k=1) | 0.8249 | 83.3% |
| **Neutrino-2 + v5-r48 s=0.25 + KV-Safe RAG (4.84 GB + 75 MB)** | 18 | 18 | 61.1% (11/18) | 61.1% (11/18, k=1) | 0.8179 | 83.3% |
| **Neutrino-2 + v3-fadapt s=0.50 (4.84 GB + 50 MB)** | 18 | 18 | 66.7% (12/18) | 66.7% (12/18, k=1) | 0.7933 | 83.3% |
| **Neutrino-2 + soup-svd64-norm1 (s=1.46) + KV-Safe RAG (4.84 GB + 100 MB)** | 18 | 18 | 61.1% (11/18) | 61.1% (11/18, k=1) | 0.7836 | 83.3% |
| **Neutrino-2 + WARP v3v7 (50/50 r=32) + KV-Safe RAG (4.84 GB + 50 MB)** | 18 | 18 | 61.1% (11/18) | 61.1% (11/18, k=1) | 0.7807 | 88.9% |
| **Neutrino-2 + soup-svd64-norm1 (s=1.46, KB25) + KV-Safe RAG (4.84 GB + 100 MB)** | 18 | 18 | 55.6% (10/18) | 55.6% (10/18, k=1) | 0.7665 | 83.3% |
| **Neutrino-2 + soup-svd64 (50/30/20) (4.84 GB + 100 MB)** | 18 | 18 | 55.6% (10/18) | 55.6% (10/18, k=1) | 0.7550 | 77.8% |
| **Neutrino-2 + soup-svd64 (50/30/20) + KV-Safe RAG (4.84 GB + 100 MB)** | 18 | 18 | 50.0% (9/18) | 50.0% (9/18, k=1) | 0.7416 | 83.3% |
| **Neutrino-2 + v2-fadapt s=0.25 (4.84 GB + 2.19 MB)** | 18 | 18 | 55.6% (10/18) | 55.6% (10/18, k=1) | 0.7403 | 77.8% |
| **Neutrino-2 + KV-Safe RAG (4.84 GB)** | 18 | 18 | 55.6% (10/18) | 55.6% (10/18, k=1) | 0.7296 | 77.8% |
| **Neutrino-2 + v6-rft-dpo s=0.50 + KV-Safe RAG (4.84 GB + 50 MB)** | 18 | 18 | 50.0% (9/18) | 50.0% (9/18, k=1) | 0.7200 | 83.3% |
| **Neutrino-2 + v4-r128 s=0.50 + KV-Safe RAG (4.84 GB + 200 MB)** | 18 | 18 | 44.4% (8/18) | 44.4% (8/18, k=1) | 0.7183 | 83.3% |
| **Neutrino-2 + WARP v3v7 (50/50 r=32) (4.84 GB + 50 MB)** | 18 | 18 | 50.0% (9/18) | 50.0% (9/18, k=1) | 0.7079 | 72.2% |
| **Neutrino-2 + v4-r128 s=0.50 (4.84 GB + 200 MB)** | 18 | 18 | 50.0% (9/18) | 50.0% (9/18, k=1) | 0.7038 | 77.8% |
| **Neutrino-2 + v5-r48 s=0.25 (4.84 GB + 75 MB)** | 18 | 18 | 50.0% (9/18) | 50.0% (9/18, k=1) | 0.6541 | 72.2% |
| **Neutrino-2 + v8-rft-dpo s=0.50 (4.84 GB + 50 MB)** | 18 | 18 | 47.1% (8/18) | 44.4% (8/18, k=1) | 0.6530 | 77.8% |
| **Neutrino-2 + v7-rft-dpo s=0.35 (4.84 GB + 50 MB)** | 18 | 18 | 38.9% (7/18) | 38.9% (7/18, k=1) | 0.6376 | 77.8% |
| **Neutrino-2 + v6-rft-dpo s=0.50 (4.84 GB + 50 MB)** | 18 | 18 | 44.4% (8/18) | 44.4% (8/18, k=1) | 0.6138 | 77.8% |
| **Neutrino-2 + v3-r32 s=0.50 + Upgraded GW/KB (4.84 GB + 50 MB)** | 18 | 18 | 38.9% (7/18) | 38.9% (7/18, k=1) | 0.5986 | 83.3% |
| **Qwen3-8B-4bit (base) + GW15A (4.62 GB)** | 18 | 18 | 18.8% (3/16, *2 err*) | 16.7% (3/18, k=1) | 0.2488 | 72.2% |
| **Qwen3-8B-4bit-o11y + GW15A (4.84 GB)** | 18 | 18 | 18.8% (3/16, *2 err*) | 16.7% (3/18, k=1) | 0.2030 | 72.2% |

## Category Breakdown (Pass^k / Mean Reward)

| Category | O11y-1 Flash (18-task slice, k=3) | Neutrino-2 + v3-fadapt s=0.50 + KV-Safe RAG (4.84 GB + 50 MB) | Neutrino-2 + v4-r128 s=0.20 + KV-Safe RAG (4.84 GB + 200 MB) | Neutrino-2 + v7-rft-dpo s=0.35 + KV-Safe RAG (4.84 GB + 50 MB) | Neutrino-2 + v5-r48 s=0.25 + KV-Safe RAG (4.84 GB + 75 MB) | Neutrino-2 + v3-fadapt s=0.50 (4.84 GB + 50 MB) | Neutrino-2 + soup-svd64-norm1 (s=1.46) + KV-Safe RAG (4.84 GB + 100 MB) | Neutrino-2 + WARP v3v7 (50/50 r=32) + KV-Safe RAG (4.84 GB + 50 MB) | Neutrino-2 + soup-svd64-norm1 (s=1.46, KB25) + KV-Safe RAG (4.84 GB + 100 MB) | Neutrino-2 + soup-svd64 (50/30/20) (4.84 GB + 100 MB) | Neutrino-2 + soup-svd64 (50/30/20) + KV-Safe RAG (4.84 GB + 100 MB) | Neutrino-2 + v2-fadapt s=0.25 (4.84 GB + 2.19 MB) | Neutrino-2 + KV-Safe RAG (4.84 GB) | Neutrino-2 + v6-rft-dpo s=0.50 + KV-Safe RAG (4.84 GB + 50 MB) | Neutrino-2 + v4-r128 s=0.50 + KV-Safe RAG (4.84 GB + 200 MB) | Neutrino-2 + WARP v3v7 (50/50 r=32) (4.84 GB + 50 MB) | Neutrino-2 + v4-r128 s=0.50 (4.84 GB + 200 MB) | Neutrino-2 + v5-r48 s=0.25 (4.84 GB + 75 MB) | Neutrino-2 + v7-rft-dpo s=0.35 (4.84 GB + 50 MB) | Neutrino-2 + v6-rft-dpo s=0.50 (4.84 GB + 50 MB) | Neutrino-2 + v3-r32 s=0.50 + Upgraded GW/KB (4.84 GB + 50 MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dashboarding` | 66.7% (0.932) | 33.3% (0.774) | 33.3% (0.832) | 0.0% (0.629) | 33.3% (0.774) | 33.3% (0.832) | 33.3% (0.801) | 33.3% (0.832) | 0.0% (0.629) | 0.0% (0.629) | 0.0% (0.629) | 0.0% (0.499) | 0.0% (0.267) | 33.3% (0.600) | 33.3% (0.774) | 0.0% (0.536) | 33.3% (0.832) | 0.0% (0.397) | 33.3% (0.565) | 33.3% (0.333) | 0.0% (0.397) |
| `grafana_api` | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) |
| `investigation` | 100.0% (1.000) | 66.7% (0.882) | 33.3% (0.549) | 33.3% (0.565) | 33.3% (0.766) | 66.7% (0.765) | 66.7% (0.765) | 66.7% (0.765) | 66.7% (0.882) | 33.3% (0.549) | 33.3% (0.648) | 66.7% (0.765) | 33.3% (0.648) | 66.7% (0.765) | 33.3% (0.648) | 33.3% (0.766) | 66.7% (0.765) | 66.7% (0.882) | 33.3% (0.565) | 33.3% (0.648) | 33.3% (0.682) |
| `loki_query` | 100.0% (1.000) | 33.3% (0.598) | 33.3% (0.598) | 66.7% (0.756) | 33.3% (0.496) | 33.3% (0.496) | 0.0% (0.264) | 0.0% (0.338) | 0.0% (0.338) | 66.7% (0.756) | 0.0% (0.249) | 66.7% (0.741) | 66.7% (0.842) | 0.0% (0.338) | 33.3% (0.598) | 33.3% (0.407) | 0.0% (0.338) | 66.7% (0.756) | 0.0% (0.338) | 0.0% (0.233) | 0.0% (0.163) |
| `prometheus_query` | 66.7% (0.957) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 66.7% (0.749) | 66.7% (0.749) | 66.7% (0.930) | 100.0% (1.000) | 33.3% (0.566) | 66.7% (0.749) | 33.3% (0.745) | 33.3% (0.752) | 100.0% (1.000) | 66.7% (0.749) | 33.3% (0.556) | 33.3% (0.819) | 66.7% (0.930) | 66.7% (0.759) |
| `tempo_query` | 66.7% (0.974) | 66.7% (0.923) | 100.0% (1.000) | 100.0% (1.000) | 66.7% (0.872) | 66.7% (0.667) | 66.7% (0.872) | 100.0% (1.000) | 100.0% (1.000) | 66.7% (0.667) | 66.7% (0.923) | 66.7% (0.872) | 66.7% (0.872) | 66.7% (0.872) | 33.3% (0.538) | 33.3% (0.538) | 33.3% (0.538) | 33.3% (0.333) | 33.3% (0.538) | 33.3% (0.538) | 33.3% (0.590) |

## Serving & KV-Cache Infrastructure Metrics (18-Task Live Docker)

| Run | Total Runtime (s) | Avg Wall / Trial (s) | Speedup vs. Pre-Fix (`361.22s`) | Requests OK | KV Cached | Resets to `25,586` | `pos=0` Resets | Proxy 5xx | Harbor Exceptions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **v7-rft-dpo s=0.35** *(RAG=off, fastest!)* | **1,943** | **107.9** | **3.35×** | 234/234 | **234/234** | 18 | **0** | **0** | **0** |
| **v6-rft-dpo s=0.50** *(RAG=off)* | 1,979 | 109.9 | 3.29× | 242/242 | **242/242** | 18 | **0** | **0** | **0** |
| **v5-r48 s=0.25 + KV-Safe RAG** *(fastest RAG!)* | 2,090 | 116.1 | 3.11× | 214/214 | 213/214 | 18 | 1 | **0** | **0** |
| **soup-svd64-norm1 (s=1.46, KB25) + RAG** *(W12 F1)* | 2,274 | 126.3 | 2.86× | 215/215 | 213/215 | 18 | 0 *(intra-task)* | **0** | **0** |
| **WARP v3v7 (50/50 r=32)** *(RAG=off, W13)* | 2,295 | 127.5 | 2.83× | 287/287 | **287/287** | 19 | **0** | **0** | **0** |
| **v3-r32 s=0.50 + KV-Safe RAG** *(champion)* | 2,424 | 134.7 | 2.68× | 202/202 | 202/202 | 18 | **0** | **0** | 1 |
| **v5-r48 s=0.25** *(RAG=off)* | 2,470 | 137.2 | 2.63× | 269/269 | **269/269** | 19 | **0** | **0** | 2 *(600s timeouts)* |
| **v3-r32 s=0.50 + Upgraded GW/KB** *(W11 S2 neg)* | 2,485 | 138.1 | 2.62× | 226/226 | 224/226 | 17 | 0 *(intra-task)* | **0** | 1 *(600s timeout)* |
| **v6-rft-dpo s=0.50 + KV-Safe RAG** *(W11 S3)* | 2,510 | 139.4 | 2.59× | 234/234 | 233/234 | 19 | 1 | **0** | **0** |
| **v4-r128 s=0.50** *(RAG=off)* | 2,548 | 141.6 | 2.55× | 224/224 | 224/224 | 18 | **0** | **0** | **0** |
| **KV-Safe RAG** *(no adapter)* | 2,587 | 143.7 | 2.51× | 227/227 | 227/227 | 18 | **0** | **0** | **0** |
| **WARP v3v7 (50/50 r=32) + RAG** *(W13)* | 2,591 | 143.9 | 2.51× | 222/222 | 220/222 | 17 | 0 *(intra-task)* | **0** | **0** |
| **soup-svd64-norm1 (s=1.46) + RAG** *(W11 S1)* | 2,604 | 144.7 | 2.50× | 234/234 | 233/234 | 18 | 1 | **0** | 1 *(600s timeout)* |
| **v4-r128 s=0.50 + KV-Safe RAG** | 2,658 | 147.7 | 2.45× | 284/284 | 283/284 | 19 | 1 | **0** | 1 *(64k ctx overflow)* |
| **v3-r32 s=0.50** *(RAG=off)* | 2,714 | 150.8 | 2.40× | 330/332 | 329/332 | 19 | 1 | **0** | 1 |
| **soup-svd64 (50/30/20)** *(RAG=off)* | 2,727 | 151.5 | 2.38× | 250/250 | **250/250** | 18 | **0** | **0** | 1 *(600s timeout)* |
| **v7-rft-dpo s=0.35 + KV-Safe RAG** *(W12 F2)* | 2,755 | 153.1 | 2.36× | 208/208 | 207/208 | 20 | 1 | **0** | **0** |
| **v4-r128 s=0.20 + KV-Safe RAG** | 2,789 | 154.9 | 2.33× | 211/211 | 210/211 | 18 | 1 | **0** | 2 *(600s timeouts)* |
| **soup-svd64 (50/30/20) + KV-Safe RAG** | 3,190 | 177.2 | 2.04× | 222/222 | 221/222 | 18 | 1 | **0** | **0** |
| **v2-fadapt s=0.25** *(RAG=off)* | 3,204 | 178.0 | 2.03× | 285/286 | 283/286 | 17 | **0** | **0** | **0** |

## Wave 13 Analysis — Collinear WiSE-FT / WARP Soup (`v3 + v7`, `49.98 MB`)

- Because `v7-rft-dpo` was warm-started from `v3-r32`, merging `v3:0.50 + v7:0.50` into `r=32` (`49.98 MB`) retained **`99.9934%` Frobenius energy** (`norm_ratio=0.9895`, zero rescaling needed, live logit diff vs exact `r=64` concat only `0.0027`).
- **24-task local screen**: **`soup-v3v7-50-50-r32`** won decisively: **`79.2% (19/24), 72/79 (91.1%), 100% RCA/TraceQL/Err, 22 stop / 2 max_steps, 4.42 steps, 21.64s, 27.6 tok/s`** vs `exact r=64` (`75.0%`, `68/79`, `21.98s`) and `60/40 r=32` (`66.7%`, `66/79`, `21.71s`).
- **Live Docker `grafana/o11y-bench` v1.1** (exact Wave 6 `ProxyConfig()` defaults + 25-chunk KB):
  - **`WARP v3v7 (50/50 r=32) + KV-Safe RAG`**: **`61.1% (11/18), 0.7807 Mean Reward, 88.9% Det Checks (ties champ!), 0.109 Harbor official (ties all-time high!), 0 exceptions, 143.9s/trial`**. Cleanly combined `v3`'s **`dashboarding 33.3% (0.832)`** + **`investigation 66.7% (0.765)`** with `v7`'s **`tempo_query 100.0% (1.000)`** (`grafana_api 100%`, `prometheus_query 66.7% [0.749]`, `loki_query 0.0% [0.338]`).
  - **`WARP v3v7 (50/50 r=32)` (`RAG=off`)**: **`50.0% (9/18), 0.7079 Mean Reward (+0.0703 vs `v7` raw, +0.0941 vs `v6` raw!), 127.5s/trial (2.83×), 287/287 cached, 0 pos0, 0 exceptions`** (`grafana_api 100%`, `prometheus_query 100%`).
  - **Overall `k=1` leader**: **`v3-r32 s=0.50 + KV-Safe RAG` (`49.98 MB`, `0.8628` Mean Reward, `66.7%` Pass@1, `88.9%` Det Checks)**; see Wave 14 `k=3` (54t/model) analysis below and in [reports/o11y_bench_v1_1_k3_comparison.md](o11y_bench_v1_1_k3_comparison.md).

## Wave 14 Analysis — Multi-Trial `k=3` (54t/Model) & Iterative Round 2 `v7 → v8-rft-dpo`

- **Multi-trial `k=3` live leaderboard (`54` trials/model, Wave 6 defaults + 25-chunk KB)**:
  - **`v7-rft-dpo s=0.35 + KV-Safe RAG`**: **`0.7595` Mean Reward (#1)**, `50.0%` Pass@1 (`27/54`), `27.8%` Pass^3 (`5/18`), **`77.8%` Pass@3 (`14/18`)**, `5 / 9 / 4` (`3/3 / flaky / 0/3`), `141.1s/t`, `704/704` cached, `1` intra-task `pos=0`, `0` 5xx, `2` exc.
  - **`v8-rft-dpo s=0.50 + KV-Safe RAG`**: **`0.7186` Mean Reward (#2, `+0.0208` vs `v3`)**, `47.1%` Pass@1 (`24/51`, `3` err), **`33.3%` Pass^3 (`6/18`, ties #1)**, `55.6%` Pass@3 (`10/18`), `6 / 4 / 8` (lowest flakiness!), **`122.3s/t` (fastest `k=3`, `2.95×`)**, `638/638` cached, **`0` intra-task `pos=0`**, `0` 5xx, `1` exc.
  - **`v3-r32 s=0.50 + KV-Safe RAG`**: `0.6978` Mean Reward (#3), `50.0%` Pass@1 (`26/52`, `2` err), **`33.3%` Pass^3 (`6/18`, ties #1)**, `66.7%` Pass@3 (`12/18`), `6 / 6 / 6`, `126.9s/t`, `690/690` cached, **`0` intra-task `pos=0`**, `0` 5xx, `1` exc, **`87.0%` Det Checks (#1)**, **`0.091` Harbor off. (#1)**.
- **`v8-rft-dpo s=0.50` (`RAG=off`, `k=1`, `18t`)**: **`47.1% (8/17)`, `0.6530` Mean Reward (`+0.0154` vs `v7` raw, `+0.0392` vs `v6` raw), `77.8%` Det Checks, `128.6s/t` (`2.81×`), `234/234` cached, `0` `pos=0`, `0` 5xx, `2` exc** (`find-slow-requests` `AgentTimeoutError`, `find-slow-traces` `NonZeroAgentExitCodeError`). Jumped on `loki_query` (`0% → 66.7%`), `tempo_query` (`33.3% → 66.7%`), and `investigation` (`0.565 → 0.766`), while `dashboarding` dropped (`0.565 → 0.130`).

## Wave 15 Update — New All-Time `k=3` Champion: `v9-rft-dpo s=0.25 + GW15A` (`0.7979`, `0` Exc!)

- **`compact_tempo_metrics=True` (`-92.5%` on `query_tempo_metrics`) + `max_tool_chars=48000`** eliminated `ContextWindowExceededError` across all `126` Wave 15 live Docker trials.
- **`v9-rft-dpo s=0.25 + GW15A` (`49.98 MB`, `k=3`, `54t`, default temp)**: **`0.7979` Mean Reward (#1 all-time `k=3`, `+0.1001` vs `v3`, `+0.0384` vs `v7`), `54.9%` Pass@1 (`28/51`, #1!), `33.3%` Pass^3 (`6/18`, tied #1!), `0` Harbor exceptions (`list-services-traces 3/3 [1.0]`), `loki_query 0.866 (33.3% Pass^3)`, `tempo_query 0.847`**. Full breakdown in [reports/o11y_bench_v1_1_k3_comparison.md](o11y_bench_v1_1_k3_comparison.md).

## Wave 16 — Matched-Footprint Showdown: `Qwen3-8B-4bit` (`4.62–4.84 GB`) vs `Neutrino-2` (`4.84–4.89 GB`)

- **`serve_mlx.py` KV prefix caching** (pinned single-thread `mlx-worker` executor): achieved **`202/202` (`92.9%` tok)** on base and **`264/264` (`92.6%` tok)** on fine-tuned, **`0` ctx overflows @ `40,960`**, **`0` HTTP 400/5xx**, **`0` MLX errors**.
- **`Qwen3-8B-4bit` (base, `4.62 GB`)**: Local 24t **`33.3% (8/24), 41/79 checks, 15.20s, 21.4 tok/s`**; Live 18t **`18.8% (3/16), 0.2488 Mean Reward, 72.2% Det Checks, 8 AgentTimeoutError, 214.0s/t`**.
- **`Qwen3-8B-4bit-o11y` (ft, `4.84 GB`, `7,522` ex, `val_loss: 0.581 → 0.339 [-41.7%]`)**: Local 24t **`33.3% (8/24), 44/79 checks, traceql 25%→100%, err_rec 13.3% (4/30), 22.21s, 17.8 tok/s`**; Live 18t **`18.8% (3/16), 0.2030 Mean Reward, 72.2% Det Checks, 13 exc (12 timeouts + 1 non-zero exit), 275.3s/t`**. (`k=3` gate `<55% / <0.78` did not trigger.)
- **Verdict at ~4.8 GB**: **`Neutrino-2 v9-rft-dpo s=0.25 + GW15A` (`4.89 GB`, `k=3`: `54.9%`, `0.7979`, `0` exc, `129.2s/t`)** crushed Apache-2.0 `Qwen3-8B-4bit` (both base and LoRA) by **`+36.1 pp` Pass@1, `+0.5949` Mean Reward, `2.1×` faster wall-clock, and `0` vs `13` exceptions**!
