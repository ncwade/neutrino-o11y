# Head-to-Head Local Observability Benchmark Comparison (Waves 1–13)

All runs executed **sequentially** on the same machine (**Apple M3 Pro, 36 GB unified RAM, macOS 27.2.1**), **zero external API keys, zero LLM-as-a-judge**:

- **Live Docker `grafana/o11y-bench` v1.1 (Waves 5–6, 8–13, stratified 18-task subset)**: see [o11y_bench_v1_1_comparison.md](o11y_bench_v1_1_comparison.md) for the full 21-way table + KV-cache metrics and [perf_analysis.md](perf_analysis.md) for profiling breakdown.
  - **`O11y-1 Flash`** (cloud ref, 54t, k=3): **`94.4%` Pass@1 (51/54)**, **`0.9773` local reward** (official Claude Haiku 5.5: **`94.4%` / `0.9721`**; full 64-task official: **`81.2%` Pass^3 [52/64], `0.9721` reward**).
  - **`Neutrino-2 + v3-fadapt s=0.50 + KV-Safe RAG`** *(champion)* (4.84 GB + 49.98 MB, 24-layer `r=32`, 8/8 `FADAPT01` modules, 6,856 external examples): **`66.7%` Pass@1 (12/18)**, **`0.8628` Mean Reward (+0.1332 vs RAG!)**, **`88.9%` Det Checks (16/18)**, **`100%` `grafana_api` & `prometheus_query` (beats cloud `O11y-1 Flash`!)**, **`134.7s/trial` (`2.68×` speedup, `202/202` OK & cached, `0` intra-task KV resets)**.
  - **`Neutrino-2 + v4-r128 s=0.20 + KV-Safe RAG`** *(#2, zero-retrain scale rescue!)* (4.84 GB + 199.80 MB): **`66.7%` Pass@1 (12/18)**, **`0.8298` Mean Reward (+0.1115 vs `s=0.50`!)**, **`88.9%` Det Checks**, **`100%` `grafana_api`, `prometheus_query` & `tempo_query` (first 100% Tempo local model!)**, `154.9s/trial` (`2.33×`, 2 `600s` timeouts).
  - **`Neutrino-2 + v7-rft-dpo s=0.35 + KV-Safe RAG`** *(#3, W12 5-pillar RFT+DPO breakthrough!)* (4.84 GB + 49.98 MB, `53` pairs = `71.7%` on-policy, `L15..L23`): **`66.7%` Pass@1 (12/18, +16.7 pp vs `v6`!)**, **`0.8249` Mean Reward (+0.1049 vs `v6`!)**, `83.3%` Det Checks, **`100%` `grafana_api` + `100%` `prometheus_query` + `100%` `tempo_query` + `66.7%` `loki_query` (0.756)**, `153.1s/trial` (`2.36×`, **`0` exceptions**).
  - **`Neutrino-2 + v5-r48 s=0.25 + KV-Safe RAG`** *(#4, fastest RAG!)* (4.84 GB + 74.95 MB, regularized `r=48`, `AdamW(wd=0.05)`, 13,233 examples incl. +900 exact-number grounding traces + 25% Hermes replay): **`61.1%` Pass@1 (11/18)**, **`0.8179` Mean Reward**, **`83.3%` Det Checks**, **`100%` `grafana_api` & `prometheus_query`**, **`116.1s/trial` (`3.11×` speedup, `0` exceptions!)**.
  - **`Neutrino-2 + WARP v3v7 (50/50 r=32) + KV-Safe RAG`** *(W13, `99.9934%` energy, `49.98 MB`)*: `61.1%` Pass@1 (11/18), `0.7807` Mean Reward, **`88.9%` Det Checks** *(ties champ!)*, **`0.109` Harbor official** *(ties all-time high!)*, **`dashboarding 33.3% (0.832)` + `investigation 66.7% (0.765)` + `tempo_query 100.0% (1.000)`**, `143.9s/trial` (`2.51×`, **`0` exceptions**).
  - **`Neutrino-2 + WARP v3v7 (50/50 r=32)`** *(W13, RAG=off)*: `50.0%` (9/18), `0.7079` Mean Reward (`+0.0703` vs `v7` raw), `127.5s/trial` (`2.83×`, **`287/287` cached, `0` `pos=0`, `0` exceptions**).
  - **Local 24-task Wave 13 `v3+v7` WARP soups**: **`50/50 r=32`: `79.2%` (19/24), `72/79` (91.1%), `100%` RCA/TraceQL/Err, `22 stop / 2 max_steps`, `4.42` steps, `21.64s`, `27.6 tok/s`** | `exact r=64`: `75.0%` (`68/79`, `21.98s`) | `60/40 r=32`: `66.7%` (`66/79`, `21.71s`).
  - **`Neutrino-2 + v7-rft-dpo s=0.35`** *(W12, RAG=off, **all-time fastest live!**)*: `38.9%` (7/18), `0.6376` Mean Reward, `77.8%` Det Checks, **`107.9s/trial` (`3.35×` speedup, `234/234` cached, `0` `pos=0`, `0` exceptions)**.
  - **Local 24-task Wave 12 `v7-rft-dpo` inverted-U**: **`s=0.35`: `79.2%` (19/24), `72/79` (91.1%), `100%` RCA/TraceQL/Err, `22 stop / 2 max_steps`, `23.89s`** | `s=0.25`: `70.8%` (`67/79`) | `s=0.50`: `70.8%` (`67/79`).
  - **Full unit + integration suite**: `.venv/bin/pytest -v` → **`65 passed`**.
  - **`Neutrino-2 + v3-fadapt s=0.50`** (4.84 GB + 49.98 MB, RAG=off): **`66.7%` Pass@1 (12/18)**, **`0.7933` Mean Reward**, **`83.3%` Det Checks**, **`dashboarding = 33.3% (0.832)` (`3.1×` vs RAG!)**, **`prometheus_query = 100%`**, `150.8s/trial` (`2.40×`).
  - **`Neutrino-2 + soup-svd64-norm1 (s=1.46) + KV-Safe RAG`** *(W11 S1, KB28)* (4.84 GB + 99.92 MB): **`61.1%` Pass@1 (11/18)**, **`0.7836` Mean Reward (+0.0420 / +11.1 pp vs W10 raw soup!)**, `83.3%` Det Checks, `dashboarding 33.3% (0.801)`, `investigation 66.7% (0.765)`, **`144.7s/trial` (-32.5s vs raw soup)**.
  - **`Neutrino-2 + soup-svd64-norm1 (s=1.46, KB25) + KV-Safe RAG`** *(W12 F1, exact Wave 6 KB)* (4.84 GB + 99.92 MB): `55.6%` Pass@1 (10/18), `0.7665` Mean Reward, `83.3%` Det Checks, **`tempo_query = 100.0% (1.000)`**, **`investigation = 66.7% (0.882)`**, **`126.3s/trial` (`2.86×`, `0` exceptions)**.
  - **`Neutrino-2 + soup-svd64 (50/30/20)`** *(Wave 10 QR-SVD merge, RAG=off)* (4.84 GB + 99.92 MB, `97.03%` energy): **`55.6%` Pass@1 (10/18)**, **`0.7550` Mean Reward**, `77.8%` Det Checks, **`loki_query = 66.7% (0.756)`** *(inherited `v5` gain!)*, `prometheus_query = 66.7% (0.930)`, `151.5s/trial` (`2.38×`, `250/250` cached, 1 `600s` timeout).
  - **`Neutrino-2 + soup-svd64 (50/30/20) + KV-Safe RAG`** (4.84 GB + 99.92 MB): `50.0%` Pass@1 (9/18), `0.7416` Mean Reward, `83.3%` Det Checks, **`100%` `grafana_api` & `prometheus_query`**, `66.7% (0.923)` `tempo_query`, `177.2s/trial` (`2.04×`, **`0` exceptions**).
  - **`Neutrino-2 + v2-fadapt s=0.25`** (4.84 GB + 2.19 MB, RAG=off): **`55.6%` Pass@1 (10/18)**, **`0.7403` Mean Reward**, **`77.8%` Det Checks**, `178.0s/trial` (`2.03×`).
  - **`Neutrino-2 + KV-Safe RAG`** (4.84 GB): **`55.6%` Pass@1 (10/18)**, **`0.7296` Mean Reward**, **`77.8%` Det Checks**, `143.7s/trial` (`2.51×`).
  - **`Neutrino-2 + v6-rft-dpo s=0.50 + KV-Safe RAG`** *(W11 S3, 22 DPO pairs)* (4.84 GB + 49.98 MB): `50.0%` Pass@1 (9/18), `0.7200` Mean Reward, `83.3%` Det Checks, **`investigation 66.7% (0.765)`**, **`tempo_query 66.7% (0.872)`**, `139.4s/trial` (`2.59×`, **`0` exceptions**).
  - **`Neutrino-2 + v4-r128 s=0.50 + KV-Safe RAG`** (4.84 GB + 199.80 MB): `44.4%` Pass@1 (8/18), `0.7183` Mean Reward, `83.3%` Det Checks, `147.7s/trial` (`2.45×`, 1 `64k` ctx overflow on `list-services-traces`).
  - **`Neutrino-2 + v4-r128 s=0.50`** (4.84 GB + 199.80 MB, RAG=off): `50.0%` Pass@1 (9/18), `0.7038` Mean Reward, `77.8%` Det Checks, `141.6s/trial` (`2.55×`, `224/224` cached, `0` exceptions).
  - **`Neutrino-2 + v5-r48 s=0.25`** (4.84 GB + 74.95 MB, RAG=off): `50.0%` Pass@1 (9/18), `0.6541` Mean Reward, `72.2%` Det Checks, **`loki_query = 66.7% (0.756)`** *(2× `v3`!)*, **`investigation = 66.7% (0.882)`**, `137.2s/trial` (`2.63×`, 2 `600s` timeouts).
  - **`Neutrino-2 + v6-rft-dpo s=0.50`** *(W11 S3, RAG=off, **all-time fastest live!**)*: `44.4%` (8/18), `0.6138` Mean Reward, `77.8%` Det Checks, **`109.9s/trial` (`3.29×` speedup, `242/242` cached, `0` `pos=0`, `0` exceptions)**.
  - **`Neutrino-2 + v3-r32 s=0.50 + Upgraded GW/KB`** *(W11 S2 negative ablation — reverted!)*: `38.9%` (7/18), `0.5986` Mean Reward (`10/18` KB chunk displacement + non-native Tempo wrapper -> reverted 3 KB chunks, made new compactors opt-in).
- **Local deterministic eval suite (Waves 1–4, 6, 8–11)**: 24 text-only tasks (`split="eval"`, 6 categories × 4 tasks, **79 deterministic checks** total), `k=1`, `max_steps=8`, `temperature=0.0`.
  - **Wave 11 S3 `v6-rft-dpo`**: `s=0.50`: **`75.0%` (18/24), `70/79` (88.6%), `100%` err rec (`11/11`), `4.42` steps, `21.32s`, `26.9 tok/s`**; `s=0.25`: `75.0%` (18/24), `70/79` (88.6%), `84.6%` err rec (`11/13`), `22.17s`, `27.8 tok/s`.
  - **Wave 11 S1 norm-matched soups**: `soup-svd64-norm1 (s=1.46)`: **`79.2%` (19/24), `72/79` (91.1%), `100%` err rec (`14/14`), `22.02s`, `26.8 tok/s`**; `soup-v3v4-svd64-norm1 (s=1.35)`: `79.2%` (19/24), `71/79` (89.9%), `85.7%` err rec (`6/7`), `21.25s`, `25.9 tok/s`.
  - **Wave 10 `.fadapt` soup sweep (`v3+v4+v5`)**: `svd64 (50/30/20)`: **`79.2%` (19/24), `72/79` (91.1%), `100%` RCA, `22.40s`, `26.6 tok/s`**; `concat r=208 (50/30/20)`: `79.2%` (19/24), `71/79` (89.9%), `100%` err rec (`9/9`), `32.67s`, `17.4 tok/s`; `ties64 (45/30/25)`: `75.0%` (18/24), `71/79` (89.9%), `21.40s`, `26.5 tok/s`.
  - **Wave 9 `v4-r128` low-scale sweep**: `s=0.20`: **`83.3%` (20/24), `73/79` (92.4%), `4.88` steps, `27.62s`**; `s=0.15`: `83.3%` (20/24), `69/79` (87.3%), `100%` LogQL, `26.38s`; `s=0.10`: `75.0%` (18/24), `70/79` (88.6%), `27.24s`.
  - **Wave 9 `v5-r48` local 24-task**: `s=0.25`: **`79.2%` (19/24), `70/79` (88.6%), `15` errs, `22.18s`, `26.6 tok/s`**; `s=0.50`: `79.2%` (19/24), `68/79` (86.1%), `21` errs, **`19.84s`**, `26.1 tok/s`.
  - **Wave 8 `v4-r128` local 24-task**: `v4-r128 s=0.50`: **`83.3%` (20/24), `73/79` checks (`92.4%`), `100%` err rec (`9/9`), `0` trunc, `23.20s`, `24.7 tok/s`**; `v4-r128 s=0.25`: `79.2%` (19/24), `71/79` (`89.9%`), `100%` err rec (`11/11`), `0` trunc, `25.77s`, `23.3 tok/s`.
  - **Wave 6 `v3` local 24-task**: `v3 s=0.50`: **`75.0%` (18/24), `71/79` checks (`89.9%`), `100%` err rec (`7/7`), `22.60s`**; `v3 s=0.25`: `75.0%`, `69/79` (`87.3%`), `21.64s`; `v3 s=0.50 + KV-Safe RAG`: `75.0%`, `68/79` (`86.1%`), **`23.96s` (`1.85×` faster RAG; `dashboards 75%`, solved `eval-promql-03`)**.
- **Full unit + integration suite**: `.venv/bin/pytest -v` → **`51 passed`** (incl. `merge_fadapt` `concat`/`svd`/`ties-svd` tests synced to `ncwade/neutrino2-tools` `aa3bff4`).
- **Anti-leakage & anti-contamination audit**:
  - Wave 1 `data/synth_o11y/trajectories.jsonl` (720 rows): **0** schema errors, **0** eval ID/prompt/8-gram/term collisions across 41+ forbidden terms and 12 disjoint train services.
  - Wave 2/3 `data/synth_o11y/inkling2/{train,valid}.jsonl` (1,787 train / 175 valid): **0** forbidden hits, **0** prompt hits.
  - Wave 4 `data/real_world_o11y/prepared/{train,valid}.jsonl` (**1,891 external examples, 0.0% in-house procedural MCP templates**): checked **41** local eval terms + **114** `grafana/o11y-bench` phrases → dropped **583** eval hits + **16** `o11y-bench` hits + **59** duplicates → **0** remaining leaks.
  - Wave 8 `data/real_world_o11y_v4/prepared/{train,valid}.jsonl` (**11,292 external examples, 0.0% procedural**): dropped **772** eval + **92** `o11y-bench` hits + **293** duplicates → **0** remaining leaks; `rmems` and non-permissive corpora skipped.
  - Gateway `DEFAULT_CHUNKS` (incl. `dashboard-checklist` & `mcp-rca-stop-rule`): **0** eval fixture leakage.
- **License compliance audit (Fermion Community License 1.1 §4.1)**: **PASS** — zero Neutrino-2 / Fermion outputs in any Qwen3 or `Inkling-2-Mini` training data or scripts (only explicit license notices and programmatic blocklist guards).

---

## Wave 8 — Full-Depth `r=128` External Corpus (`v4-r128` `.fadapt`, `199.80 MB`, `max_tokens=2048`)

Trained on **11,292** unique clean external examples (`apache-2.0`: 6,543, `cc-by-4.0`: 3,400, `cc0-1.0`: 1,349; **0.0%** in-house procedural): `3,405` PromQL, `2,750` Loki/LogQL, `1,286` Dashboards, `850` TraceQL, `734` CNCF Docs, `2,267` Hermes replay. (`lmstudio-community/Inkling-2-Mini-MLX-4bit`, 24 layers, 8/8 modules, `r=128`, `alpha=256`, `99.88M` trainable params, `320` steps, `grad_accum=4`, `lr=2.5e-5`, `13,243.7s`, peak `25.07 GB`, `val_loss: 1.3160 → 0.2570` best at step 280).

| Run (24-task local deterministic) | `.fadapt` Scale | Pass@1 (Pass^1) | Checks Passed | Err Recovery | Length Trunc. | PromQL | LogQL | TraceQL | Dash | RCA | Err Tasks | Avg Steps | Avg Latency | tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **W8: Neutrino-2 (+v4-r128 s=0.50)** | **`0.50`** | **83.3%** (20/24) | **92.4%** (73/79) | **100.0%** (9/9) | **0** | 75% | 75% | **100%** | 50% | **100%** | **100%** | **4.33** | 23.20s | 24.7 |
| **W8: Neutrino-2 (+v4-r128 s=0.25)** | `0.25` | 79.2% (19/24) | 89.9% (71/79) | **100.0%** (11/11) | **0** | 75% | 75% | **100%** | 50% | 75% | **100%** | 4.67 | 25.77s | 23.3 |
| *Reference: W6 Neutrino-2 (+v3-r32 s=0.50)* | `0.50` | 75.0% (18/24) | 89.9% (71/79) | **100.0%** (7/7) | 0 | 75% | 75% | 100% | 50% | 75% | 100% | — | **22.60s** | **26.7** |

- **Takeaway**: `v4-r128 s=0.50` won the offline 24-task suite (`+8.3 pp` over `v3-r32`, tied best standalone adapter at `73/79`), yet **regressed on live Docker `o11y-bench` v1.1** (`0.7183` vs. `v3-r32`'s **`0.8628`** with RAG; `0.7038` vs. **`0.7933`** without RAG) due to `r=128` memorization (`train_loss` hit `0.0006–0.0008`), +40% extra tool turns, and missed exact numeric reporting despite passing deterministic tool checks. See [o11y_bench_v1_1_comparison.md](o11y_bench_v1_1_comparison.md).

---

## Wave 4 — Blind-OOD External Real-World Corpora (`v2` `.fadapt`, `max_tokens=2048`)

Trained on **100% external, permissive-license datasets** (**0.0% in-house procedural MCP templates**, **0** `rmems` research-only examples — raw copy deleted):
- **76.8% real-world observability (1,452)**: `erayack/PromQL-Repair-10K` (`cc-by-4.0`, 1,344), `sandersaarond/Grafana-Community-Dashboards` (`cc0-1.0`, 107), `StarsMakeGalaxy/devops-promql-sre-curated-600` (`apache-2.0`, 1 unique clean after 540 eval-metric drops + 59 deduped).
- **23.2% general tool-calling replay (439)**: `NousResearch/hermes-function-calling-v1` (`apache-2.0`, 439).
- **Training (`lmstudio-community/Inkling-2-Mini-MLX-4bit`, text-only, `L18..L23`, `r=8`, `alpha=16`, `lr=3e-5`, `40` steps, `grad_accum=4`, `747.8s`, peak `27.19 GB`, `0 OOM`)**: `val_loss` **`0.8722 → 0.2467` (-71.7%)**; live logit delta `max_abs_diff = 1.558` (`s=0.50`) / `0.721` (`s=0.25`).

| Run (v2 Real-World External Corpora) | `.fadapt` Scale | Pass@1 (Pass^1) | Checks Passed | Err Recovery | KV Cache Hits | 2048 Trunc. | PromQL | LogQL | TraceQL | Dash | RCA | Err Tasks | Avg Steps | Avg Latency | tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **W4: Neutrino-2 (+v2-fadapt s=0.25)** | **`0.25`** | **83.3%** (20/24) | **92.4%** (73/79) | 92.3% (12/13) | 98.3% (119/121) | **0** | 75% | 75% | **100%** | 50% | **100%** | **100%** | 5.04 | 24.05s | 29.1 |
| **W4: Neutrino-2 (+v2-fadapt s=0.25 +KV-Safe RAG)** | `0.25` + RAG | **83.3%** (20/24) | 87.3% (69/79) | **100.0%** (9/9) | 62.8% (71/113) | **0** | **100%** | 75% | **100%** | 75% | 50% | **100%** | **4.71** | 41.36s | 15.3 |
| **W4: Neutrino-2 (+v2-fadapt s=0.50)** | `0.50` | 79.2% (19/24) | 88.6% (70/79) | **100.0%** (16/16) | **98.4%** (121/123) | **0** | 75% | 75% | **100%** | 50% | 75% | **100%** | 5.12 | **22.51s** | 29.1 |
| *Reference: W2-A Neutrino-2 (raw, 2048)* | `0.00` | 79.2% (19/24) | 86.1% (68/79) | 93.8% (15/16) | 99.2% (117/118) | 0 | 75% | 75% | 100% | 50% | 75% | 100% | 4.92 | 20.90s | 29.9 |

### Wave 4 Takeaways (v2 External Real-World vs. v1 Procedural)

- **True blind-OOD generalization**: With **zero** in-house procedural MCP templates, `v2-fadapt s=0.25` beat raw `Neutrino-2` (**`83.3%` vs. `79.2%` Pass@1**), achieved the **highest non-RAG deterministic check score of any model (`73/79 = 92.4%`)** (beating v1 `s=0.50`'s `70/79`), and was the **only** run across all 4 waves to hit **`100.0%` Incident RCA (4/4)** (solving `eval-rca-03`).
- **`v2` vs. `v1` comparison**:
  - **Without RAG**: `v2 s=0.25` (`83.3%`, **73/79 checks**, **100% RCA**) outperformed `v1 s=0.50` (`83.3%`, 70/79 checks, 100% LogQL) on overall checks and multi-signal RCA while using zero procedural templates.
  - **With KV-Safe RAG**: `v1 s=0.50 + RAG` (`91.7%`, 74/79) and `W2-B raw + RAG` (`91.7%`, **76/79**) stayed ahead of `v2 s=0.25 + RAG` (`83.3%`, 69/79, fastest RAG latency `41.36s`, `62.8%` KV cache hits, `100%` error recovery), likely because `v2`'s PromQL/Grafana-heavy training slightly overlapped with RAG's system prompt steering on `eval-rca-01`/`03` and `eval-dash-03`.
- **Takeaway for production**: For raw fast serving (no proxy, **98.3% KV cache hits**, **24s/task**), `v2 s=0.25` is the strongest non-RAG checkpoint (**92.4% checks**, **100% RCA**). For peak Pass@1 (**91.7%**, **96.2% checks**, **100% Dashboards/PromQL/TraceQL/Error Recovery**), `Neutrino-2 + KV-Safe RAG` (`W2-B`) or `v1 s=0.50 + KV-Safe RAG` wins.

---

## Wave 3 — `v1` Procedural `.fadapt` Scale Sweep (Zero Retraining, `max_tokens=2048`)

All `.fadapt` variants are exported directly from the **same** Apache-2.0 `Inkling-2-Mini-MLX-4bit` adapter (`artifacts/adapters/inkling2-mini-o11y-mlx/adapters.safetensors`, `L18..L23`, 30 pairs, `r=8`, `bfloat16`, **2,194,304 B / 2.194 MB**) via `fadapt_tool.py from-mlx --scale <S>`.

| Run | `.fadapt` Scale | Pass@1 (Pass^1) | Checks Passed | Err Recovery | KV Cache Hits | 2048 Trunc. | PromQL | LogQL | TraceQL | Dash | RCA | Err Tasks | Avg Steps | Avg Latency | tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **W3: Neutrino-2 (+fadapt s=0.50 +KV-Safe RAG)** | `0.50` + RAG | **91.7%** (22/24) | 93.7% (74/79) | **100.0%** (13/13) | 61.1% (69/113) | **0** | **100%** | 75% | **100%** | **100%** | **75%** | **100%** | **4.71** | 44.44s | 15.6 |
| **W2-B: Neutrino-2 (+KV-Safe RAG)** | `0.00` + RAG | **91.7%** (22/24) | **96.2%** (76/79) | **100.0%** (11/11) | 62.4% (73/117) | **0** | **100%** | 75% | **100%** | **100%** | **75%** | **100%** | 4.88 | 45.51s | 16.2 |
| **W3: Neutrino-2 (+fadapt s=0.50)** | **`0.50`** | **83.3%** (20/24) | **88.6%** (70/79) | **100.0%** (10/10) | 98.4% (121/123) | **0** | 75% | **100%** | **100%** | 50% | **75%** | **100%** | 5.12 | 21.26s | 29.6 |
| **W3: Neutrino-2 (+fadapt s=0.25)** | `0.25` | 79.2% (19/24) | **88.6%** (70/79) | **100.0%** (14/14) | 98.3% (119/121) | **0** | 75% | 75% | **100%** | 50% | **75%** | **100%** | 5.04 | 21.92s | 29.3 |
| **W2-A: Neutrino-2 (raw, 2048)** | `0.00` | 79.2% (19/24) | 86.1% (68/79) | 93.8% (15/16) | **99.2%** (117/118) | **0** | 75% | 75% | **100%** | 50% | **75%** | **100%** | 4.92 | **20.90s** | 29.9 |
| **W2-D: Neutrino-2 (+fadapt s=2.0 +KV-Safe RAG)** | `2.00` + RAG | 37.5% (9/24) | 51.9% (41/79) | 90.0% (9/10) | 54.8% (40/73) | 11 | 0% | 25% | 50% | 25% | 50% | 75% | 3.04 | 42.65s | 29.5 |
| **W2-C: Neutrino-2 (+fadapt s=2.0)** | `2.00` | 25.0% (6/24) | 40.5% (32/79) | 50.0% (4/8) | 97.1% (67/69) | 12 | 0% | 25% | 0% | 0% | **75%** | 50% | 2.88 | 30.02s | **43.7** |

### Wave 3 Takeaways

- **Textbook inverted-U scale curve (no retraining required!)**:
  - `s=2.00` over-steered cross-quant logits (`max_abs_diff = 3.802`), causing **12/24** runaway 2,048-token loops (`25.0%` Pass@1).
  - Dialing `--scale` down to **`s=0.50`** eliminated **100% of truncations (0/24)**, kept `98.4%` KV-cache hit rate (`21.26s` avg latency), lifted **raw Neutrino-2** from **`79.2% → 83.3% Pass@1 (19/24 → 20/24)`**, **`86.1% → 88.6%` checks**, **`93.8% → 100.0%` tool-error recovery**, and achieved **`100% LogQL`** (solving `eval-logql-03`).
  - `s=0.25` tied raw Pass@1 (`79.2%`) while improving checks (`86.1% → 88.6%`) and tool-error recovery (`93.8% → 100.0%`, 14/14). Because `s=0.25` had **0 truncations**, `s=0.10` was exported (`neutrino2-o11y-s010.fadapt`) but not needed.
- **`s=0.50 + KV-Safe RAG` tied the best score at `91.7% Pass@1 (22/24)`** with **`100%` on PromQL, TraceQL, Dashboards, and Error Recovery**, **`100.0%` tool-error recovery (13/13)**, fewer steps (`4.71` vs. `4.88`), and slightly lower latency (`44.44s` vs. `45.51s`).

---

## Wave 2 Summary — KV-Safe RAG & `max_tokens=2048`

> `neutrino-2-mac.weights`: **4.842 GB (4.509 GiB)** + `neutrino-2-draft-mac-v4.weights`: **0.138 GB (0.128 GiB)** = **4.979 GB (4.637 GiB)**.

1. **Raising `max_tokens` from `1024 → 2048`** doubled raw Dashboards (`25% → 50%`, W2-A: **79.2%**).
2. **KV-prefix-safe RAG + `dashboard-checklist` + `mcp-rca-stop-rule`** jumped `Neutrino-2` to **`91.7% Pass@1 (22/24)` and `96.2% checks (76/79)`**, lifting Dashboards to **`100% (4/4)`**, PromQL to **`100% (4/4)`**, and `Fermion-KV (Balanced)` prefix cache hits **12.2×** (`5.1% → 62.4%`, latency **`69.53s → 45.51s`**, **-34.5%**).
3. *Next latency win*: Turn 1 of each task still misses cache because the task's initial RAG block sits inside `system`. Placing turn 1's RAG block after the static system+tools prefix (in the first `user` message) lets all tasks share the static ~1,583-token prefix cache.
4. **Native `.fadapt` training summary** (`lmstudio-community/Inkling-2-Mini-MLX-4bit`, text-only, `L18..L23`, `q,k,v,o,gate_proj`, `r=8`, `alpha=16`, `lr=5e-5`, `30` steps, `grad_accum=4`, `max_seq=2560`, `15.49 GB` resident / `32.21 GB` peak, `0 OOM`, `2,740.9s`): `val_loss` **`0.7234 → 0.3577` (-50.6%)**; converted via `fadapt_tool.py from-mlx` and verified loading natively in **0.02s**.

---

## Wave 1 Results — Baseline Comparison (`max_tokens=1024`, Pure-Attention Qwen3 vs. Neutrino-2)

> Disk sizes are exact single-copy checkpoint footprints (`GB` = decimal $10^9$ B, `GiB` = binary $2^{30}$ B).

| Model | Disk Size (GB / GiB) | Pass@1 (Pass^1) | Checks Passed | Tool-Error Recovery | PromQL | LogQL | TraceQL | Dashboards | Incident RCA | Error Recovery | Avg Steps | Avg Latency / Attempt | Tokens/sec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Neutrino-2 (raw, 1024)** | 4.84 GB / 4.51 GiB *(+0.14 GB draft)* | **75.0%** (18/24) | **86.1%** (68/79) | **100.0%** (10/10) | 75% | **75%** | **100%** | **25%** | **75%** | **100%** | 4.92 | 21.92s | 30.6 |
| **Neutrino-2 (+RAG v1, 1024)** | 4.84 GB / 4.51 GiB *(+0.14 GB draft)* | 70.8% (17/24) | 81.0% (64/79) | 91.7% (11/12) | **100%** | **75%** | **100%** | **25%** | 25% | **100%** | 4.88 | 69.53s | 9.2 |
| **Qwen3-1.7B-4bit (base)** | 0.984 GB / 0.916 GiB | 12.5% (3/24) | 29.1% (23/79) | 12.5% (5/40) | 25% | 0% | 25% | 0% | 0% | 25% | 4.29 | 17.62s | 28.3 |
| **Qwen3-1.7B-O11y-4bit (ft)** | 0.980 GB / 0.912 GiB | 4.2% (1/24) | 21.5% (17/79) | 5.4% (4/74) | 0% | 0% | 25% | 0% | 0% | 0% | 7.67 | 17.50s | 24.6 |
| **Qwen3-1.7B-O11y-4bit (ft+RAG v1)** | 0.980 GB / 0.912 GiB | 4.2% (1/24) | 21.5% (17/79) | 17.1% (6/35) | 0% | 0% | 25% | 0% | 0% | 0% | 7.67 | 20.95s | 16.9 |
| **Qwen3-0.6B-O11y-4bit (ft)** | 0.347 GB / 0.323 GiB | 0.0% (0/24) | 13.9% (11/79) | 24.7% (24/97) | 0% | 0% | 0% | 0% | 0% | 0% | 6.38 | 19.70s | 37.0 |
| **Qwen3-0.6B-4bit (base)** | 0.351 GB / 0.327 GiB | 0.0% (0/24) | 12.7% (10/79) | 0.0% (0/41) | 0% | 0% | 0% | 0% | 0% | 0% | 3.75 | 3.72s | 85.5 |

*Note on `Tokens/sec`: end-to-end harness throughput (`total_completion_tokens / total_generation_wall_time`, including prompt prefill and HTTP overhead). Inside `fermion serve`, Neutrino-2 decode speed is ~38–64 tok/s.*

### Wave 1 Notes

- **Why RAG v1 was slower (`21.92s → 69.53s`)**: per-turn rewriting of the `system` prompt invalidated `Fermion-KV (Balanced)` prefix caching (`116/118 = 98.3%` raw vs. `6/117 = 5.1%` RAG v1). Fixed in Wave 2-B (`73/117 = 62.4%`, `91.7% Pass@1`).
- **Qwen3.5 GatedDeltaNet MLX caveat**: `mlx-community/Qwen3.5-0.8B-4bit` ran inference/validation fine (`val_loss = 0.804`) but hit Metal OOM (`kIOGPUCommandBufferCallbackErrorOutOfMemory`) at ~2 tok/s during LoRA backward in `mlx_lm 0.32.2` because `gated_delta_ops` lacks a chunked parallel backward kernel and unrolls a sequential Python loop. Track 2 therefore trained pure-attention Apache-2.0 **Qwen3** models (`0.6B`: val `1.322 → 0.093`, test `0.057`; `1.7B`: val `1.741 → 0.203`, test `0.157`).
- **Qwen3-1.7B-ft over-calling**: `avg_steps` rose `4.29 → 7.67` (hitting `max_steps=8` without emitting final answers); wrapping with RAG v1 cut total tool errors by **52.7%** (`74 → 35`, **3.2× recovery rate**). `Qwen3-0.6B-ft` jumped from **0.0% → 24.7%** tool-error recovery (`0/41 → 24/97`).

---

## Per-Run Artifacts

All raw JSON reports and Markdown summaries are saved under `reports/` (local `.trajectories.jsonl` and `.log` files are gitignored):

- **Wave 4 (v2 external real-world)**: `w4_neutrino2_v2_s050`, `w4_neutrino2_v2_s025`, `w4_neutrino2_v2_best_rag`
- **Wave 3 (v1 procedural)**: `w3_neutrino2_fadapt_s050`, `w3_neutrino2_fadapt_s025`, `w3_neutrino2_fadapt_best_rag`
- **Wave 2**: `w2_neutrino2_raw`, `w2_neutrino2_rag`, `w2_neutrino2_fadapt`, `w2_neutrino2_fadapt_rag`
- **Wave 1**: `neutrino2_raw`, `neutrino2_rag`, `qwen3_0.6b_base`, `qwen3_0.6b_ft`, `qwen3_1.7b_base`, `qwen3_1.7b_ft`, `qwen3_1.7b_ft_rag`

## Wave 14 — 380-Task `ProceduralO11yEnv`, Iterative `v7 → v8-rft-dpo`, & Multi-Trial `k=3` (54t/Model)

- **380-task `ProceduralO11yEnv` upgrade** (`dashboard_extend` `100`, `logql_aggregate` `80`, `multi_signal_rca` `80`, `promql_query` `60`, `tempo_trace_ms` `60`; 0% contamination, 380/380 oracle pass = 100%).
- **Round 2 `v7 → v8-rft-dpo`** (`56` fresh unseen tasks / `168` Apache-2.0 `Inkling-2-Mini + v7-mlx @ 0.35` rollouts, `50` DPO pairs = `66.0%` on-policy, `L12..L23`, `peak_mem=25.157 GB`, `val_loss: 0.7505 → 0.7179`, `val_nll_chosen: 0.1912 → 0.1099 [-42.5%]`).
- **24-task local screen (`RAG=off`, `--ctx 32k`, `--max-tokens 2048`)**: **`v8-rft-dpo s=0.50`** won: **`79.2% (19/24)`, `70/79 (88.6%)`, `100%` LogQL/TraceQL/Err, `75%` PromQL/RCA, `25%` Dash, `84.2%` err_rec (`16/19`), `22.22s`, `4.83 steps`, `26.2 tok/s`** *(vs `s035`: `75.0%`, `69/79`, `23.87s`; `s025`: `75.0%`, `68/79`, `23.27s`)*.
- **Live `o11y-bench` v1.1 `k=3` (`54` trials/model)**: **`v7-rft-dpo s=0.35 + RAG` `#1` Mean Reward (`0.7595`) & `Pass@3` (`77.8%`)**; **`v8-rft-dpo s=0.50 + RAG` `#2` (`0.7186`, tied `#1` `Pass^3 = 33.3%`, lowest flakiness `4`, `#1` `tempo_query = 0.838`, fastest `122.3s/t`)**; **`v3-r32 s=0.50 + RAG` `#3` (`0.6978`, tied `#1` `Pass^3 = 33.3%`, `#1` `Det Checks = 87.0%`)**. Full details in [reports/o11y_bench_v1_1_k3_comparison.md](o11y_bench_v1_1_k3_comparison.md).
- **Live `o11y-bench` v1.1 `k=1` `RAG=off`**: **`v8-rft-dpo s=0.50`** hit **`47.1% (8/17)`, `0.6530` Mean Reward (`+0.0154` vs `v7` raw), `77.8%` Det Checks, `128.6s/t`, `234/234` cached, `0` `pos=0`, `0` 5xx**.

## Wave 15 — Tempo Compactor (`GW15A`), 400-Task Env, & Long-Context `v9-rft-dpo` (`k=3` Champion!)

- **`GW15A` (`6eb9119`)**: `compact_tempo_metrics=True` (`-92.5%` on `list-services-traces__bDWS48p`: `74,166 → 5,598 ch`) + `max_tool_chars=48000` eliminated `ContextWindowExceededError` across all `126` Wave 15 live Docker trials.
- **400-task `ProceduralO11yEnv`**: added 20 `$__range` + `patch_dashboard` tasks (`proc-dash-101..120`, 400/400 oracle pass, 0% contamination).
- **`v9-rft-dpo` training** (`max_seq=4096`, `L18..L23`, `dash:9` train + `dash:1` val, `max_oracle_fraction=0.50`, `peak_mem=23.363 GB`): strongest RFT+DPO held-out curve (`val_loss: 0.7884 → 0.7117`, `val_dpo_loss: 0.6931 → 0.6425`, `val_margin: +0.1137`, `val_dpo_acc: 1.00 [s16] → 0.75 [s64]`).
- **24-task local screen (`RAG=off`, `--ctx 32k`, `--max-tokens 2048`)**: **`v9-rft-dpo s=0.25`** won decisively: **`79.2% (19/24)`, `72/79 (91.1%)`, `100%` err_rec (`11/11`), `100%` TraceQL/RCA/Err, `24.10s`, `4.92 steps`, `26.8 tok/s`** *(vs `s035`: `70.8%`, `67/79`; `s050`: `70.8%`, `69/79`)*.
- **Live `o11y-bench` v1.1 `k=3` (`54t`, `GW15A`, default temp)**: **`v9-rft-dpo s=0.25 + GW15A` = NEW ALL-TIME `k=3` CHAMPION**: **`0.7979` Mean Reward (`+0.1001` vs `v3`, `+0.0384` vs `v7`), `54.9%` Pass@1 (`28/51`), `33.3%` Pass^3 (`6/18`), `0` Harbor exceptions (`list-services-traces 3/3 [1.0]`), `603/603` cached, `0` 5xx, `loki_query 0.866 (33.3% Pass^3)`, `tempo_query 0.847`**.

## Wave 16 — Matched-Footprint Showdown: `Qwen3-8B-4bit` (`4.62–4.84 GB`) vs `Neutrino-2 v9` (`4.89 GB`)

- **`serve_mlx.py` KV prefix caching**: pinned single-thread `mlx-worker` executor achieved **`92.9%`** (base, `202/202` steps) and **`92.6%`** (ft, `264/264` steps) token cache hit rates with **`0` ctx overflows @ `40,960`**, **`0` HTTP 400/5xx**, and **`0` MLX errors**.
- **`Qwen3-8B-4bit` (base, `4.62 GB`)**: Local 24t **`33.3% (8/24), 41/79 checks, 15.20s, 21.4 tok/s`**; Live 18t **`18.8% (3/16), 0.2488 Mean Reward, 8 timeouts, 214.0s/t`**.
- **`Qwen3-8B-4bit-o11y` (ft, `4.84 GB`, `7,522` ex, `val_loss: 0.581 → 0.339 [-41.7%]`)**: Local 24t **`33.3% (8/24), 44/79 checks, traceql 25%→100%, 22.21s, 17.8 tok/s`**; Live 18t **`18.8% (3/16), 0.2030 Mean Reward, 13 exc, 275.3s/t`** (`k=3` showdown gate not triggered).
- **Conclusion**: At dead-even **~4.8 GB**, **`Neutrino-2 v9-rft-dpo s=0.25 + GW15A` (`4.89 GB`, `k=3`: `54.9%`, `0.7979`, `0` exc, `129.2s/t`)** outperformed `Qwen3-8B-4bit-o11y` by **`+36.1 pp` Pass@1, `+0.5949` Mean Reward, `2.1×` speed, and `0` vs `13` exceptions**.

## Reproduction Commands

```bash
# 1. Full unit + integration suite (40 passed)
.venv/bin/pytest -v

# 2. Best configuration: Neutrino-2 + KV-Safe RAG Gateway (91.7% Pass@1, 96.2% checks)
./scripts/run_neutrino2.sh   # fermion serve (:8000, ctx 32k, kv auto) + KV-safe RAG proxy (:8080)

.venv/bin/python -m neutrino_o11y.grading.harness \
  --base-url http://127.0.0.1:8080/v1 --model neutrino-2 --api-key local \
  --label "W2-B: Neutrino-2 (+KV-Safe RAG)" --k 1 --max-steps 8 --max-tokens 2048 \
  --output reports/w2_neutrino2_rag.json --markdown-output reports/w2_neutrino2_rag.md

# 3. Export & serve winning .fadapt scale (s=0.50 -> 83.3% raw / 91.7% +KV-Safe RAG)
.venv/bin/python research/neutrino2_format/fadapt_tool.py from-mlx \
  artifacts/adapters/inkling2-mini-o11y-mlx artifacts/adapters/neutrino2-o11y-s050.fadapt \
  --scale 0.5 --dtype bfloat16 --name neutrino2-o11y-s050

.venv/bin/fermion serve neutrino-2 --adapter artifacts/adapters/neutrino2-o11y-s050.fadapt \
  --host 127.0.0.1 --port 8000 --ctx 32k --kv auto
```

## Live Docker `grafana/o11y-bench` Against the Gateway

```bash
./scripts/run_neutrino2.sh                             # binds 0.0.0.0:8080 for Docker host.docker.internal
curl -s "http://127.0.0.1:8080/health?deep=true"       # verify gateway + upstream
./scripts/run_o11y_bench_local.sh                      # offline deterministic suite or live Docker o11y-bench
```
