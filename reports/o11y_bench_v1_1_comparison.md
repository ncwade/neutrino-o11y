# grafana/o11y-bench v1.1 — Apples-to-Apples Comparison

| Run | Tasks | Trials | Pass@1 | Pass^k | Mean Reward | Det Checks Only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **O11y-1 Flash (18-task slice, k=3)** | 18 | 54 | 94.4% (51/54) | 83.3% (15/18, k=3) | 0.9773 | 98.2% |
| **Neutrino-2 + v3-fadapt s=0.50 + KV-Safe RAG (4.84 GB + 50 MB)** | 18 | 18 | 66.7% (12/18) | 66.7% (12/18, k=1) | 0.8628 | 88.9% |
| **Neutrino-2 + v4-r128 s=0.20 + KV-Safe RAG (4.84 GB + 200 MB)** | 18 | 18 | 66.7% (12/18) | 66.7% (12/18, k=1) | 0.8298 | 88.9% |
| **Neutrino-2 + v5-r48 s=0.25 + KV-Safe RAG (4.84 GB + 75 MB)** | 18 | 18 | 61.1% (11/18) | 61.1% (11/18, k=1) | 0.8179 | 83.3% |
| **Neutrino-2 + v3-fadapt s=0.50 (4.84 GB + 50 MB)** | 18 | 18 | 66.7% (12/18) | 66.7% (12/18, k=1) | 0.7933 | 83.3% |
| **Neutrino-2 + soup-svd64-norm1 (s=1.46) + KV-Safe RAG (4.84 GB + 100 MB)** | 18 | 18 | 61.1% (11/18) | 61.1% (11/18, k=1) | 0.7836 | 83.3% |
| **Neutrino-2 + soup-svd64 (50/30/20) (4.84 GB + 100 MB)** | 18 | 18 | 55.6% (10/18) | 55.6% (10/18, k=1) | 0.7550 | 77.8% |
| **Neutrino-2 + soup-svd64 (50/30/20) + KV-Safe RAG (4.84 GB + 100 MB)** | 18 | 18 | 50.0% (9/18) | 50.0% (9/18, k=1) | 0.7416 | 83.3% |
| **Neutrino-2 + v2-fadapt s=0.25 (4.84 GB + 2.19 MB)** | 18 | 18 | 55.6% (10/18) | 55.6% (10/18, k=1) | 0.7403 | 77.8% |
| **Neutrino-2 + KV-Safe RAG (4.84 GB)** | 18 | 18 | 55.6% (10/18) | 55.6% (10/18, k=1) | 0.7296 | 77.8% |
| **Neutrino-2 + v6-rft-dpo s=0.50 + KV-Safe RAG (4.84 GB + 50 MB)** | 18 | 18 | 50.0% (9/18) | 50.0% (9/18, k=1) | 0.7200 | 83.3% |
| **Neutrino-2 + v4-r128 s=0.50 + KV-Safe RAG (4.84 GB + 200 MB)** | 18 | 18 | 44.4% (8/18) | 44.4% (8/18, k=1) | 0.7183 | 83.3% |
| **Neutrino-2 + v4-r128 s=0.50 (4.84 GB + 200 MB)** | 18 | 18 | 50.0% (9/18) | 50.0% (9/18, k=1) | 0.7038 | 77.8% |
| **Neutrino-2 + v5-r48 s=0.25 (4.84 GB + 75 MB)** | 18 | 18 | 50.0% (9/18) | 50.0% (9/18, k=1) | 0.6541 | 72.2% |
| **Neutrino-2 + v6-rft-dpo s=0.50 (4.84 GB + 50 MB)** | 18 | 18 | 44.4% (8/18) | 44.4% (8/18, k=1) | 0.6138 | 77.8% |
| **Neutrino-2 + v3-r32 s=0.50 + Upgraded GW/KB (4.84 GB + 50 MB)** | 18 | 18 | 38.9% (7/18) | 38.9% (7/18, k=1) | 0.5986 | 83.3% |

## Category Breakdown (Pass^k / Mean Reward)

| Category | O11y-1 Flash (18-task slice, k=3) | Neutrino-2 + v3-fadapt s=0.50 + KV-Safe RAG (4.84 GB + 50 MB) | Neutrino-2 + v4-r128 s=0.20 + KV-Safe RAG (4.84 GB + 200 MB) | Neutrino-2 + v5-r48 s=0.25 + KV-Safe RAG (4.84 GB + 75 MB) | Neutrino-2 + v3-fadapt s=0.50 (4.84 GB + 50 MB) | Neutrino-2 + soup-svd64-norm1 (s=1.46) + KV-Safe RAG (4.84 GB + 100 MB) | Neutrino-2 + soup-svd64 (50/30/20) (4.84 GB + 100 MB) | Neutrino-2 + soup-svd64 (50/30/20) + KV-Safe RAG (4.84 GB + 100 MB) | Neutrino-2 + v2-fadapt s=0.25 (4.84 GB + 2.19 MB) | Neutrino-2 + KV-Safe RAG (4.84 GB) | Neutrino-2 + v6-rft-dpo s=0.50 + KV-Safe RAG (4.84 GB + 50 MB) | Neutrino-2 + v4-r128 s=0.50 + KV-Safe RAG (4.84 GB + 200 MB) | Neutrino-2 + v4-r128 s=0.50 (4.84 GB + 200 MB) | Neutrino-2 + v5-r48 s=0.25 (4.84 GB + 75 MB) | Neutrino-2 + v6-rft-dpo s=0.50 (4.84 GB + 50 MB) | Neutrino-2 + v3-r32 s=0.50 + Upgraded GW/KB (4.84 GB + 50 MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dashboarding` | 66.7% (0.932) | 33.3% (0.774) | 33.3% (0.832) | 33.3% (0.774) | 33.3% (0.832) | 33.3% (0.801) | 0.0% (0.629) | 0.0% (0.629) | 0.0% (0.499) | 0.0% (0.267) | 33.3% (0.600) | 33.3% (0.774) | 33.3% (0.832) | 0.0% (0.397) | 33.3% (0.333) | 0.0% (0.397) |
| `grafana_api` | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) |
| `investigation` | 100.0% (1.000) | 66.7% (0.882) | 33.3% (0.549) | 33.3% (0.766) | 66.7% (0.765) | 66.7% (0.765) | 33.3% (0.549) | 33.3% (0.648) | 66.7% (0.765) | 33.3% (0.648) | 66.7% (0.765) | 33.3% (0.648) | 66.7% (0.765) | 66.7% (0.882) | 33.3% (0.648) | 33.3% (0.682) |
| `loki_query` | 100.0% (1.000) | 33.3% (0.598) | 33.3% (0.598) | 33.3% (0.496) | 33.3% (0.496) | 0.0% (0.264) | 66.7% (0.756) | 0.0% (0.249) | 66.7% (0.741) | 66.7% (0.842) | 0.0% (0.338) | 33.3% (0.598) | 0.0% (0.338) | 66.7% (0.756) | 0.0% (0.233) | 0.0% (0.163) |
| `prometheus_query` | 66.7% (0.957) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 66.7% (0.930) | 100.0% (1.000) | 33.3% (0.566) | 66.7% (0.749) | 33.3% (0.745) | 33.3% (0.752) | 66.7% (0.749) | 33.3% (0.556) | 66.7% (0.930) | 66.7% (0.759) |
| `tempo_query` | 66.7% (0.974) | 66.7% (0.923) | 100.0% (1.000) | 66.7% (0.872) | 66.7% (0.667) | 66.7% (0.872) | 66.7% (0.667) | 66.7% (0.923) | 66.7% (0.872) | 66.7% (0.872) | 66.7% (0.872) | 33.3% (0.538) | 33.3% (0.538) | 33.3% (0.333) | 33.3% (0.538) | 33.3% (0.590) |

## Serving & KV-Cache Infrastructure Metrics (18-Task Live Docker)

| Run | Total Runtime (s) | Avg Wall / Trial (s) | Speedup vs. Pre-Fix (`361.22s`) | Requests OK | KV Cached | Resets to `25,586` | `pos=0` Resets | Proxy 5xx | Harbor Exceptions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **v6-rft-dpo s=0.50** *(RAG=off, fastest!)* | **1,979** | **109.9** | **3.29×** | 242/242 | **242/242** | 18 | **0** | **0** | **0** |
| **v5-r48 s=0.25 + KV-Safe RAG** *(fastest RAG!)* | 2,090 | 116.1 | 3.11× | 214/214 | 213/214 | 18 | 1 | **0** | **0** |
| **v3-r32 s=0.50 + KV-Safe RAG** *(champion)* | 2,424 | 134.7 | 2.68× | 202/202 | 202/202 | 18 | **0** | **0** | 1 |
| **v5-r48 s=0.25** *(RAG=off)* | 2,470 | 137.2 | 2.63× | 269/269 | **269/269** | 19 | **0** | **0** | 2 *(600s timeouts)* |
| **v3-r32 s=0.50 + Upgraded GW/KB** *(W11 S2 neg)* | 2,485 | 138.1 | 2.62× | 226/226 | 224/226 | 17 | 0 *(intra-task)* | **0** | 1 *(600s timeout)* |
| **v6-rft-dpo s=0.50 + KV-Safe RAG** *(W11 S3)* | 2,510 | 139.4 | 2.59× | 234/234 | 233/234 | 19 | 1 | **0** | **0** |
| **v4-r128 s=0.50** *(RAG=off)* | 2,548 | 141.6 | 2.55× | 224/224 | 224/224 | 18 | **0** | **0** | **0** |
| **KV-Safe RAG** *(no adapter)* | 2,587 | 143.7 | 2.51× | 227/227 | 227/227 | 18 | **0** | **0** | **0** |
| **soup-svd64-norm1 (s=1.46) + RAG** *(W11 S1)* | 2,604 | 144.7 | 2.50× | 234/234 | 233/234 | 18 | 1 | **0** | 1 *(600s timeout)* |
| **v4-r128 s=0.50 + KV-Safe RAG** | 2,658 | 147.7 | 2.45× | 284/284 | 283/284 | 19 | 1 | **0** | 1 *(64k ctx overflow)* |
| **v3-r32 s=0.50** *(RAG=off)* | 2,714 | 150.8 | 2.40× | 330/332 | 329/332 | 19 | 1 | **0** | 1 |
| **soup-svd64 (50/30/20)** *(RAG=off)* | 2,727 | 151.5 | 2.38× | 250/250 | **250/250** | 18 | **0** | **0** | 1 *(600s timeout)* |
| **v4-r128 s=0.20 + KV-Safe RAG** | 2,789 | 154.9 | 2.33× | 211/211 | 210/211 | 18 | 1 | **0** | 2 *(600s timeouts)* |
| **soup-svd64 (50/30/20) + KV-Safe RAG** | 3,190 | 177.2 | 2.04× | 222/222 | 221/222 | 18 | 1 | **0** | **0** |
| **v2-fadapt s=0.25** *(RAG=off)* | 3,204 | 178.0 | 2.03× | 285/286 | 283/286 | 17 | **0** | **0** | **0** |

## Wave 11 Stage 3 Analysis — Procedural Multi-Turn RFT+DPO (`v6-rft-dpo`, `49.98 MB`)

- Built 100% Apache-2.0 / Fermion §4.1 clean **200-task `ProceduralO11yEnv`** (`dashboard_extend`, `logql_aggregate`, `tempo_trace_ms`, `multi_signal_rca`; 0% contamination) + chunked DPO+SFT trainer (`inkling2_lora.py`, `rft_dpo.py`, frozen ref logp precompute, `L18..L23` trainable / all 384 tensors saved).
- **Rollouts** (`Inkling-2-Mini-MLX-4bit` + `v3-mlx`, 36 tasks / 72 episodes in 60m cap): `37.5%` pass (`27/72`), `41.7%` Pass@1, `50.0%` Pass@k -> **`27` DPO pairs (`9` on-policy / `18` oracle fallback; `22` train / `3` val)** + `191` RFT SFT examples (`18.9%` replay).
- **Training**: `val_loss 0.8304 → 0.7171 (-13.6%)`, `val_dpo_loss 0.6931 → 0.6197 (-10.6%)`, `val_margin 0.0000 → +0.1661`, `val_dpo_acc 0.00 → 0.67`, `peak_mem=21.74 GB`, `0` NaNs.
- **24-task local**: `s=0.50`: **`75.0% (18/24), 70/79 (88.6%), 100% err rec (11/11), 4.42 steps, 21.32s, 26.9 tok/s`** | `s=0.25`: `75.0% (18/24), 70/79 (88.6%), 84.6% err rec (11/13), 22.17s, 27.8 tok/s`.
- **Live Docker `grafana/o11y-bench` v1.1** (Wave 6 `ProxyConfig()` defaults):
  - **`v6-rft-dpo s=0.50` (`RAG=off`)**: set the **all-time live speed record (`109.9s/trial` — `3.29×` speedup, `242/242` cached, `0` `pos=0`, `0` exceptions!)**, scoring `44.4% (8/18), 0.6138` Mean Reward.
  - **`v6-rft-dpo s=0.50 + KV-Safe RAG`**: `50.0% (9/18), 0.7200` Mean Reward, `83.3%` Det Checks, `139.4s/trial`, **`0` exceptions** (`investigation 66.7% [0.765]`, `tempo_query 66.7% [0.872]`, `grafana_api 100%`).
  - **Honest takeaway**: the RFT+DPO mechanics and speed/stability gains worked cleanly, but **`22` DPO training pairs (67% oracle fallback) on `L18..L23` only** was too small and over-sharpened brevity/style, drifting off **`v3-r32 s=0.50 + KV-Safe RAG` (`0.8628`, #1 champion)**. Scaling on-policy RFT+DPO will need ~10× more diverse on-policy preference pairs.
