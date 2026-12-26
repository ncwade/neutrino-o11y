# grafana/o11y-bench v1.1 — Apples-to-Apples Comparison

| Run | Tasks | Trials | Pass@1 | Pass^k | Mean Reward | Det Checks Only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **O11y-1 Flash (18-task slice, k=3)** | 18 | 54 | 94.4% (51/54) | 83.3% (15/18, k=3) | 0.9773 | 98.2% |
| **Neutrino-2 + v3-fadapt s=0.50 + KV-Safe RAG (4.84 GB + 50 MB)** | 18 | 18 | 66.7% (12/18) | 66.7% (12/18, k=1) | 0.8628 | 88.9% |
| **Neutrino-2 + v4-r128 s=0.20 + KV-Safe RAG (4.84 GB + 200 MB)** | 18 | 18 | 66.7% (12/18) | 66.7% (12/18, k=1) | 0.8298 | 88.9% |
| **Neutrino-2 + v5-r48 s=0.25 + KV-Safe RAG (4.84 GB + 75 MB)** | 18 | 18 | 61.1% (11/18) | 61.1% (11/18, k=1) | 0.8179 | 83.3% |
| **Neutrino-2 + v3-fadapt s=0.50 (4.84 GB + 50 MB)** | 18 | 18 | 66.7% (12/18) | 66.7% (12/18, k=1) | 0.7933 | 83.3% |
| **Neutrino-2 + v2-fadapt s=0.25 (4.84 GB + 2.19 MB)** | 18 | 18 | 55.6% (10/18) | 55.6% (10/18, k=1) | 0.7403 | 77.8% |
| **Neutrino-2 + KV-Safe RAG (4.84 GB)** | 18 | 18 | 55.6% (10/18) | 55.6% (10/18, k=1) | 0.7296 | 77.8% |
| **Neutrino-2 + v4-r128 s=0.50 + KV-Safe RAG (4.84 GB + 200 MB)** | 18 | 18 | 44.4% (8/18) | 44.4% (8/18, k=1) | 0.7183 | 83.3% |
| **Neutrino-2 + v4-r128 s=0.50 (4.84 GB + 200 MB)** | 18 | 18 | 50.0% (9/18) | 50.0% (9/18, k=1) | 0.7038 | 77.8% |
| **Neutrino-2 + v5-r48 s=0.25 (4.84 GB + 75 MB)** | 18 | 18 | 50.0% (9/18) | 50.0% (9/18, k=1) | 0.6541 | 72.2% |

## Category Breakdown (Pass^k / Mean Reward)

| Category | O11y-1 Flash (18-task slice, k=3) | Neutrino-2 + v3-fadapt s=0.50 + KV-Safe RAG (4.84 GB + 50 MB) | Neutrino-2 + v4-r128 s=0.20 + KV-Safe RAG (4.84 GB + 200 MB) | Neutrino-2 + v5-r48 s=0.25 + KV-Safe RAG (4.84 GB + 75 MB) | Neutrino-2 + v3-fadapt s=0.50 (4.84 GB + 50 MB) | Neutrino-2 + v2-fadapt s=0.25 (4.84 GB + 2.19 MB) | Neutrino-2 + KV-Safe RAG (4.84 GB) | Neutrino-2 + v4-r128 s=0.50 + KV-Safe RAG (4.84 GB + 200 MB) | Neutrino-2 + v4-r128 s=0.50 (4.84 GB + 200 MB) | Neutrino-2 + v5-r48 s=0.25 (4.84 GB + 75 MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dashboarding` | 66.7% (0.932) | 33.3% (0.774) | 33.3% (0.832) | 33.3% (0.774) | 33.3% (0.832) | 0.0% (0.499) | 0.0% (0.267) | 33.3% (0.774) | 33.3% (0.832) | 0.0% (0.397) |
| `grafana_api` | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) |
| `investigation` | 100.0% (1.000) | 66.7% (0.882) | 33.3% (0.549) | 33.3% (0.766) | 66.7% (0.765) | 66.7% (0.765) | 33.3% (0.648) | 33.3% (0.648) | 66.7% (0.765) | 66.7% (0.882) |
| `loki_query` | 100.0% (1.000) | 33.3% (0.598) | 33.3% (0.598) | 33.3% (0.496) | 33.3% (0.496) | 66.7% (0.741) | 66.7% (0.842) | 33.3% (0.598) | 0.0% (0.338) | 66.7% (0.756) |
| `prometheus_query` | 66.7% (0.957) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 33.3% (0.566) | 66.7% (0.749) | 33.3% (0.752) | 66.7% (0.749) | 33.3% (0.556) |
| `tempo_query` | 66.7% (0.974) | 66.7% (0.923) | 100.0% (1.000) | 66.7% (0.872) | 66.7% (0.667) | 66.7% (0.872) | 66.7% (0.872) | 33.3% (0.538) | 33.3% (0.538) | 33.3% (0.333) |

## Serving & KV-Cache Infrastructure Metrics (18-Task Live Docker)

| Run | Total Runtime (s) | Avg Wall / Trial (s) | Speedup vs. Pre-Fix (`361.22s`) | Requests OK | KV Cached | Resets to `25,586` | `pos=0` Resets | Proxy 5xx | Harbor Exceptions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **v5-r48 s=0.25 + KV-Safe RAG** *(fastest!)* | **2,090** | **116.1** | **3.11×** | 214/214 | 213/214 | 18 | 1 | **0** | **0** |
| **v3-r32 s=0.50 + KV-Safe RAG** *(champion)* | 2,424 | 134.7 | 2.68× | 202/202 | 202/202 | 18 | **0** | **0** | 1 |
| **v5-r48 s=0.25** *(RAG=off)* | 2,470 | 137.2 | 2.63× | 269/269 | **269/269** | 19 | **0** | **0** | 2 *(600s timeouts)* |
| **v4-r128 s=0.50** *(RAG=off)* | 2,548 | 141.6 | 2.55× | 224/224 | 224/224 | 18 | **0** | **0** | **0** |
| **KV-Safe RAG** *(no adapter)* | 2,587 | 143.7 | 2.51× | 227/227 | 227/227 | 18 | **0** | **0** | **0** |
| **v4-r128 s=0.50 + KV-Safe RAG** | 2,658 | 147.7 | 2.45× | 284/284 | 283/284 | 19 | 1 | **0** | 1 *(64k ctx overflow)* |
| **v3-r32 s=0.50** *(RAG=off)* | 2,714 | 150.8 | 2.40× | 330/332 | 329/332 | 19 | 1 | **0** | 1 |
| **v4-r128 s=0.20 + KV-Safe RAG** | 2,789 | 154.9 | 2.33× | 211/211 | 210/211 | 18 | 1 | **0** | 2 *(600s timeouts)* |
| **v2-fadapt s=0.25** *(RAG=off)* | 3,204 | 178.0 | 2.03× | 285/286 | 283/286 | 17 | **0** | **0** | **0** |

## Wave 9 Analysis — Scale Rescue (`v4-r128 s=0.20`) & Regularized `v5-r48`

1. **Zero-retraining scale rescue (`v4-r128 s=0.50 → s=0.20`)**:
   - Dialing `v4-r128` down to **`s=0.20`** completely eliminated the Wave 8 regression: **`44.4% → 66.7%` Pass@1 (+22.3 pp)**, **`0.7183 → 0.8298` Mean Reward (+0.1115)**, **`83.3% → 88.9%` Det Checks**, and cut upstream turns **`284 → 211` (-25.7%)**.
   - First local model to hit **`100.0%` on `grafana_api`, `prometheus_query`, AND `tempo_query`** (beating cloud `O11y-1 Flash` on both `prom` & `tempo`!) and beat `v3-r32+RAG` on `dashboarding` (`0.832` vs. `0.774`).
   - Only loss vs. champion `v3-r32` across all 18 tasks was a single `600s` `AgentTimeoutError` on `cache-refresh-lag-handoff` (`1.000 → 0.000`); excluding that timeout it would have scored **`0.8853` / `72.2%`**.
2. **Regularized `v5-r48` (`74.95 MB`, `AdamW(wd=0.05)`, +900 exact-number grounding traces, 25% Hermes replay)**:
   - Healthy training curve (`val_loss: 1.1874 → 0.3352`, `train_loss: 1.2528 → 0.5034`, zero collapse vs. `v4-r128`'s `0.0006`).
   - **`v5-r48 s=0.25 + KV-Safe RAG`** set the **all-time live speed record (`116.1s/trial` — `3.11×` speedup vs. pre-fix `361.22s`)** with **`0` exceptions** and ranked **#3 overall (`0.8179` Mean Reward, `61.1% [11/18]` Pass@1, `100%` `grafana_api` & `prometheus_query`)**.
   - **`v5-r48 s=0.25` (`RAG=off`)** doubled **`loki_query`** vs. `v3-r32` (`66.7% / 0.756` vs. `33.3% / 0.496` and `v4-r128` `0.0% / 0.338`) and tied best-ever **`investigation` (`66.7% / 0.882`)**, validating the exact-number grounding traces.
   - **`v3-r32 s=0.50 + KV-Safe RAG` (`49.98 MB`)** remains the **#1 overall champion (`0.8628` Mean Reward, `66.7%` Pass@1, `88.9%` Det Checks, `134.7s/trial`)**.
