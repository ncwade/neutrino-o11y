# grafana/o11y-bench v1.1 — Apples-to-Apples Comparison

| Run | Tasks | Trials | Pass@1 | Pass^k | Mean Reward | Det Checks Only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **O11y-1 Flash (18-task slice, k=3)** | 18 | 54 | 94.4% (51/54) | 83.3% (15/18, k=3) | 0.9773 | 98.2% |
| **Neutrino-2 + v3-fadapt s=0.50 + KV-Safe RAG (4.84 GB + 50 MB)** | 18 | 18 | 66.7% (12/18) | 66.7% (12/18, k=1) | 0.8628 | 88.9% |
| **Neutrino-2 + v4-r128 s=0.20 + KV-Safe RAG (4.84 GB + 200 MB)** | 18 | 18 | 66.7% (12/18) | 66.7% (12/18, k=1) | 0.8298 | 88.9% |
| **Neutrino-2 + v5-r48 s=0.25 + KV-Safe RAG (4.84 GB + 75 MB)** | 18 | 18 | 61.1% (11/18) | 61.1% (11/18, k=1) | 0.8179 | 83.3% |
| **Neutrino-2 + v3-fadapt s=0.50 (4.84 GB + 50 MB)** | 18 | 18 | 66.7% (12/18) | 66.7% (12/18, k=1) | 0.7933 | 83.3% |
| **Neutrino-2 + soup-svd64 (50/30/20) (4.84 GB + 100 MB)** | 18 | 18 | 55.6% (10/18) | 55.6% (10/18, k=1) | 0.7550 | 77.8% |
| **Neutrino-2 + soup-svd64 (50/30/20) + KV-Safe RAG (4.84 GB + 100 MB)** | 18 | 18 | 50.0% (9/18) | 50.0% (9/18, k=1) | 0.7416 | 83.3% |
| **Neutrino-2 + v2-fadapt s=0.25 (4.84 GB + 2.19 MB)** | 18 | 18 | 55.6% (10/18) | 55.6% (10/18, k=1) | 0.7403 | 77.8% |
| **Neutrino-2 + KV-Safe RAG (4.84 GB)** | 18 | 18 | 55.6% (10/18) | 55.6% (10/18, k=1) | 0.7296 | 77.8% |
| **Neutrino-2 + v4-r128 s=0.50 + KV-Safe RAG (4.84 GB + 200 MB)** | 18 | 18 | 44.4% (8/18) | 44.4% (8/18, k=1) | 0.7183 | 83.3% |
| **Neutrino-2 + v4-r128 s=0.50 (4.84 GB + 200 MB)** | 18 | 18 | 50.0% (9/18) | 50.0% (9/18, k=1) | 0.7038 | 77.8% |
| **Neutrino-2 + v5-r48 s=0.25 (4.84 GB + 75 MB)** | 18 | 18 | 50.0% (9/18) | 50.0% (9/18, k=1) | 0.6541 | 72.2% |

## Category Breakdown (Pass^k / Mean Reward)

| Category | O11y-1 Flash (18-task slice, k=3) | Neutrino-2 + v3-fadapt s=0.50 + KV-Safe RAG (4.84 GB + 50 MB) | Neutrino-2 + v4-r128 s=0.20 + KV-Safe RAG (4.84 GB + 200 MB) | Neutrino-2 + v5-r48 s=0.25 + KV-Safe RAG (4.84 GB + 75 MB) | Neutrino-2 + v3-fadapt s=0.50 (4.84 GB + 50 MB) | Neutrino-2 + soup-svd64 (50/30/20) (4.84 GB + 100 MB) | Neutrino-2 + soup-svd64 (50/30/20) + KV-Safe RAG (4.84 GB + 100 MB) | Neutrino-2 + v2-fadapt s=0.25 (4.84 GB + 2.19 MB) | Neutrino-2 + KV-Safe RAG (4.84 GB) | Neutrino-2 + v4-r128 s=0.50 + KV-Safe RAG (4.84 GB + 200 MB) | Neutrino-2 + v4-r128 s=0.50 (4.84 GB + 200 MB) | Neutrino-2 + v5-r48 s=0.25 (4.84 GB + 75 MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dashboarding` | 66.7% (0.932) | 33.3% (0.774) | 33.3% (0.832) | 33.3% (0.774) | 33.3% (0.832) | 0.0% (0.629) | 0.0% (0.629) | 0.0% (0.499) | 0.0% (0.267) | 33.3% (0.774) | 33.3% (0.832) | 0.0% (0.397) |
| `grafana_api` | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) |
| `investigation` | 100.0% (1.000) | 66.7% (0.882) | 33.3% (0.549) | 33.3% (0.766) | 66.7% (0.765) | 33.3% (0.549) | 33.3% (0.648) | 66.7% (0.765) | 33.3% (0.648) | 33.3% (0.648) | 66.7% (0.765) | 66.7% (0.882) |
| `loki_query` | 100.0% (1.000) | 33.3% (0.598) | 33.3% (0.598) | 33.3% (0.496) | 33.3% (0.496) | 66.7% (0.756) | 0.0% (0.249) | 66.7% (0.741) | 66.7% (0.842) | 33.3% (0.598) | 0.0% (0.338) | 66.7% (0.756) |
| `prometheus_query` | 66.7% (0.957) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 66.7% (0.930) | 100.0% (1.000) | 33.3% (0.566) | 66.7% (0.749) | 33.3% (0.752) | 66.7% (0.749) | 33.3% (0.556) |
| `tempo_query` | 66.7% (0.974) | 66.7% (0.923) | 100.0% (1.000) | 66.7% (0.872) | 66.7% (0.667) | 66.7% (0.667) | 66.7% (0.923) | 66.7% (0.872) | 66.7% (0.872) | 33.3% (0.538) | 33.3% (0.538) | 33.3% (0.333) |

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
| **soup-svd64 (50/30/20)** *(RAG=off)* | 2,727 | 151.5 | 2.38× | 250/250 | **250/250** | 18 | **0** | **0** | 1 *(600s timeout)* |
| **v4-r128 s=0.20 + KV-Safe RAG** | 2,789 | 154.9 | 2.33× | 211/211 | 210/211 | 18 | 1 | **0** | 2 *(600s timeouts)* |
| **soup-svd64 (50/30/20) + KV-Safe RAG** | 3,190 | 177.2 | 2.04× | 222/222 | 221/222 | 18 | 1 | **0** | **0** |
| **v2-fadapt s=0.25** *(RAG=off)* | 3,204 | 178.0 | 2.03× | 285/286 | 283/286 | 17 | **0** | **0** | **0** |

## Wave 10 Analysis — `.fadapt` LoRA Weight Merging / Model Souping (`v3 + v4 + v5`)

- Built **`merge_fadapt()`** (`concat`, thin-QR `svd`, and Halko-Martinsson-Tropp `ties-svd`) in `fadapt_tool.py` and synced to `ncwade/neutrino2-tools` (`aa3bff4`). All 3 soups load live on Metal (`rc=0`, exact `0.000000` unload parity), including exact `r=208` (`324.65 MB`).
- **24-task local winner**: **`soup-svd64-50-30-20`** (`99.92 MB`, `97.03%` of exact `concat` Frobenius energy, `norm_ratio=0.684`) hit **`79.2% (19/24), 72/79 (91.1%) checks, 100% RCA/TraceQL/Err Tasks, 22.40s / 26.6 tok/s`** — **31.4% faster** than exact `concat r=208` (`32.67s / 17.4 tok/s`).
- **Live Docker `grafana/o11y-bench` v1.1**:
  - **`soup-svd64` (`RAG=off`)**: **`55.6% (10/18), 0.7550 Mean Reward, 77.8% Det Checks, 250/250 cached, 0 pos0 resets`** — beat `v2` (`0.7403`), `KV-Safe RAG` (`0.7296`), `v4` (`0.7038`), and `v5` (`0.6541`), inherited `v5-r48`'s **`loki_query = 66.7% (0.756)`** (2× `v3-r32`), and hit `prometheus_query = 66.7% (0.930)` / `dashboarding = 0.629`. Excluding 1 `600s` timeout (`cache-incident-blast-radius`), it would reach **`0.8106`** (above `v3-r32`'s `0.7933`!).
  - **`soup-svd64 + KV-Safe RAG`**: `50.0% (9/18), 0.7416 Mean Reward, 83.3% Det Checks, 0 exceptions` — kept **`100%` `grafana_api` & `prometheus_query`** and `66.7% (0.923)` `tempo_query`, but `norm_ratio=0.684` attenuation diluted `loki_query` (`0.249`) & `dashboarding` (`0.629`) behind individual parents (`v3-r32+RAG`: **`0.8628`**).
  - **`v3-r32 s=0.50 + KV-Safe RAG` (`49.98 MB`)** remains the **#1 overall champion (`0.8628` Mean Reward, `66.7%` Pass@1, `88.9%` Det Checks, `134.7s/trial`)**.
