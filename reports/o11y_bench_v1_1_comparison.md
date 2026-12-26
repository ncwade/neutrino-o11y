# grafana/o11y-bench v1.1 — Apples-to-Apples Comparison

| Run | Tasks | Trials | Pass@1 | Pass^k | Mean Reward | Det Checks Only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **O11y-1 Flash (18-task slice, k=3)** | 18 | 54 | 94.4% (51/54) | 83.3% (15/18, k=3) | 0.9773 | 98.2% |
| **Neutrino-2 + v3-fadapt s=0.50 + KV-Safe RAG (4.84 GB + 50 MB)** | 18 | 18 | 66.7% (12/18) | 66.7% (12/18, k=1) | 0.8628 | 88.9% |
| **Neutrino-2 + v3-fadapt s=0.50 (4.84 GB + 50 MB)** | 18 | 18 | 66.7% (12/18) | 66.7% (12/18, k=1) | 0.7933 | 83.3% |
| **Neutrino-2 + v2-fadapt s=0.25 (4.84 GB + 2.19 MB)** | 18 | 18 | 55.6% (10/18) | 55.6% (10/18, k=1) | 0.7403 | 77.8% |
| **Neutrino-2 + KV-Safe RAG (4.84 GB)** | 18 | 18 | 55.6% (10/18) | 55.6% (10/18, k=1) | 0.7296 | 77.8% |
| **Neutrino-2 + v4-r128 s=0.50 + KV-Safe RAG (4.84 GB + 200 MB)** | 18 | 18 | 44.4% (8/18) | 44.4% (8/18, k=1) | 0.7183 | 83.3% |
| **Neutrino-2 + v4-r128 s=0.50 (4.84 GB + 200 MB)** | 18 | 18 | 50.0% (9/18) | 50.0% (9/18, k=1) | 0.7038 | 77.8% |

## Category Breakdown (Pass^k / Mean Reward)

| Category | O11y-1 Flash (18-task slice, k=3) | Neutrino-2 + v3-fadapt s=0.50 + KV-Safe RAG (4.84 GB + 50 MB) | Neutrino-2 + v3-fadapt s=0.50 (4.84 GB + 50 MB) | Neutrino-2 + v2-fadapt s=0.25 (4.84 GB + 2.19 MB) | Neutrino-2 + KV-Safe RAG (4.84 GB) | Neutrino-2 + v4-r128 s=0.50 + KV-Safe RAG (4.84 GB + 200 MB) | Neutrino-2 + v4-r128 s=0.50 (4.84 GB + 200 MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dashboarding` | 66.7% (0.932) | 33.3% (0.774) | 33.3% (0.832) | 0.0% (0.499) | 0.0% (0.267) | 33.3% (0.774) | 33.3% (0.832) |
| `grafana_api` | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) | 100.0% (1.000) |
| `investigation` | 100.0% (1.000) | 66.7% (0.882) | 66.7% (0.765) | 66.7% (0.765) | 33.3% (0.648) | 33.3% (0.648) | 66.7% (0.765) |
| `loki_query` | 100.0% (1.000) | 33.3% (0.598) | 33.3% (0.496) | 66.7% (0.741) | 66.7% (0.842) | 33.3% (0.598) | 0.0% (0.338) |
| `prometheus_query` | 66.7% (0.957) | 100.0% (1.000) | 100.0% (1.000) | 33.3% (0.566) | 66.7% (0.749) | 33.3% (0.752) | 66.7% (0.749) |
| `tempo_query` | 66.7% (0.974) | 66.7% (0.923) | 66.7% (0.667) | 66.7% (0.872) | 66.7% (0.872) | 33.3% (0.538) | 33.3% (0.538) |

## Serving & KV-Cache Infrastructure Metrics (18-Task Live Docker)

| Run | Total Runtime (s) | Avg Wall / Trial (s) | Speedup vs. Pre-Fix (`361.22s`) | Requests OK | KV Cached | Resets to `25,586` | `pos=0` Resets | Proxy 5xx | Harbor Exceptions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **v3-fadapt s=0.50 + KV-Safe RAG** | **2,424** | **134.7** | **2.68×** | 202/202 | 202/202 | 18 | **0** | **0** | 1 |
| **v4-r128 s=0.50** *(RAG=off)* | 2,548 | 141.6 | 2.55× | 224/224 | 224/224 | 18 | **0** | **0** | **0** |
| **KV-Safe RAG** *(no adapter)* | 2,587 | 143.7 | 2.51× | 227/227 | 227/227 | 18 | **0** | **0** | **0** |
| **v4-r128 s=0.50 + KV-Safe RAG** | 2,658 | 147.7 | 2.45× | 284/284 | 283/284 | 19 | 1 | **0** | 1 *(64k ctx overflow)* |
| **v3-fadapt s=0.50** *(RAG=off)* | 2,714 | 150.8 | 2.40× | 330/332 | 329/332 | 19 | 1 | **0** | 1 |
| **v2-fadapt s=0.25** *(RAG=off)* | 3,204 | 178.0 | 2.03× | 285/286 | 283/286 | 17 | **0** | **0** | **0** |

## Wave 8 Analysis — Rank `r=128` Offline Gain vs. Live Over-Fitting

- **Offline 24-task local suite improved**: `v4-r128 s=0.50` (`199.80 MB`, 24-layer `r=128`, `alpha=256`, `99.88M` trainable params, 11,292 clean external examples) jumped **+8.3 pp** over `v3-r32 s=0.50` (`83.3% [20/24], 73/79 = 92.4%` vs. `75.0% [18/24], 71/79 = 89.9%`).
- **Live Docker `grafana/o11y-bench` v1.1 regressed sharply vs. `v3-r32`**:
  - With KV-Safe RAG: `44.4% (8/18), 0.7183` Mean Reward (`-0.1445` vs. `v3-r32+RAG`: **`66.7% [12/18], 0.8628`**).
  - Without RAG: `50.0% (9/18), 0.7038` Mean Reward (`-0.0895` vs. `v3-r32`: **`66.7% [12/18], 0.7933`**).
- **Exact failure mode**:
  1. **`dashboarding` held flat** (`33.3% / 0.774` with RAG, `33.3% / 0.832` without RAG — identical to `v3-r32`).
  2. **`loki_query` did not improve** (`33.3% / 0.598` with RAG, `0.0% / 0.338` without RAG). All 3 `loki_query` deterministic checks passed in `v4` (`RAG=off`), yet final responses omitted exact numeric answers (`15004.0`, `530.0`, `889.0`, `3.0`).
  3. **Numeric grounding & tool verbosity regressions**: on `check-service-health`, `promql-burn-rate-assessment`, and `cache-refresh-lag-handoff`, `v4-r128+RAG` passed deterministic checks but missed exact final numbers (`5.0`, `0.044776`, `530.0`). It also issued **+40% more upstream turns** than `v3-r32+RAG` (`284` vs. `202`), pushing `list-services-traces` over the 64k window (`65,792 > 65,536` tokens).
  4. **Memorization indicator**: `train_loss` collapsed to `0.0006–0.0008` during `v4-r128` training (`val_loss: 1.316 → 0.257`). Scaling adapter capacity to `r=128` on static offline docs overfit style/syntax without improving live tool-output-to-answer numeric grounding; **`v3-r32 s=0.50 + KV-Safe RAG` (`49.98 MB`)** remains the champion (`0.8628` Mean Reward, `66.7%` Pass@1, `88.9%` Det Checks, `134.7s/trial`).
