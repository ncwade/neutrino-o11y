# neutrino-o11y

Local Apple-Silicon observability agent workbench comparing **Neutrino-2** (raw, behind a **KV-cache-safe Observability RAG Gateway**, and with a native cross-trained **`.fadapt` LoRA**) against **pure-attention MLX Qwen3** base and LoRA fine-tuned models on a 100% local, deterministic 24-task Grafana MCP benchmark (**zero external API keys, zero LLM-as-a-judge**).

Standalone container inspector & `.fadapt` converter tooling is also published separately at **[ncwade/neutrino2-tools](https://github.com/ncwade/neutrino2-tools)**.

## Project Journey & Key Findings

**Goal:** Specialize Fermion Research's **`4.84 GB`** [Neutrino-2](https://www.fermionresearch.com/research/neutrino-2/) (a 26.4B [looped](https://arxiv.org/abs/2502.05171) [Mixture-of-Experts (MoE)](https://en.wikipedia.org/wiki/Mixture_of_experts) model compressed via extreme sub-2-bit [quantization](https://huggingface.co/docs/optimum/concept_guides/quantization)) into a fully offline Apple-Silicon observability agent comparable to Grafana's proprietary cloud model `O11y-1 Flash` (~30.9–55.6 GB).

### 1. Reverse-Engineering the Adapter Format
- Documented the `FV51MAC1` container format and the `FADAPT01` (`.fadapt`) binary [LoRA](https://arxiv.org/abs/2106.09685) specification ([`mmap`](https://en.wikipedia.org/wiki/Mmap)-loaded, 8 hook points across 24 layers, up to rank 256) in **[ncwade/neutrino2-tools](https://github.com/ncwade/neutrino2-tools)**.
- Built a differentiable, text-only [MLX](https://github.com/ml-explore/mlx) LoRA trainer targeting the [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) `Inkling-2-Mini` twin so trained adapters (~50 MB) convert directly into `.fadapt` files that snap onto `Neutrino-2` with zero runtime overhead.

### 2. Zero-API-Key Deterministic Evaluation
- Built a 24-task offline mock-[MCP](https://modelcontextprotocol.io/) suite (`79` checks) and calibrated a local deterministic grader against all 192 official `O11y-1 Flash` trials on live [Docker](https://www.docker.com/) [grafana/o11y-bench](https://github.com/grafana/o11y-bench) v1.1 (`93.2%` trial agreement, `97.4%` rubric agreement, `+0.0009` reward delta).
- Enforced automated anti-contamination filtering against both our 24-task suite and all 64 `grafana/o11y-bench` task specs so training data never leaks exam prompts or identifiers.

### 3. Prefix-Stable Gateway & Payload Compaction
- Fixed intra-task [KV cache](https://huggingface.co/docs/transformers/kv_cache) invalidation by moving hybrid [BM25](https://en.wikipedia.org/wiki/Okapi_BM25) [RAG](https://arxiv.org/abs/2005.11401) retrieval out of the system prompt into the first user turn (keeping the ~25.6K tool/system prefix byte-identical across all turns and tasks).
- Added [idempotent](https://en.wikipedia.org/wiki/Idempotence) time-series compactors for [Prometheus](https://prometheus.io/) (`-88.5%` chars) and [Tempo](https://grafana.com/oss/tempo/) metrics (`-92.5%` chars, fixing `77,602 > 65,536` token overflows on `list-services-traces`), plus a `48,000`-char per-tool safety cap.
- **Impact:** **`~3×` faster** live Docker trials (`361s → 122–135s` avg) and **zero** context-overflow crashes.

### 4. Four Adaptation & Architecture Experiments
- **Supervised Fine-Tuning ([SFT](https://huggingface.co/docs/trl/sft_trainer), `v1`–`v5`):** Curated external [PromQL](https://prometheus.io/docs/prometheus/latest/querying/basics/), [LogQL](https://grafana.com/docs/loki/latest/query/), [TraceQL](https://grafana.com/docs/tempo/latest/traceql/), and Grafana dashboard datasets trained with [AdamW](https://arxiv.org/abs/1711.05101) weight decay. *Key lesson:* higher LoRA rank (`r=128`, ~200 MB) overfit and over-steered live runs until rescued with zero retraining by lowering the inference scale (`0.50 → 0.20`).
- **Zero-Retraining Adapter Merging (`fadapt_tool.py merge`):** Implemented exact rank concatenation, thin-QR [SVD](https://en.wikipedia.org/wiki/Singular_value_decomposition), [TIES-Merging](https://arxiv.org/abs/2306.01708), norm-matched rescaling, and collinear [WiSE-FT](https://arxiv.org/abs/2109.01903)/[WARP](https://arxiv.org/abs/2406.10200) interpolation (`>99.99%` [Frobenius energy](https://en.wikipedia.org/wiki/Matrix_norm#Frobenius_norm) retained at `r=32`). Useful for blending complementary strengths, though orthogonal merges suffered norm attenuation and did not surpass the best single checkpoint.
- **Iterative On-Policy [RFT](https://arxiv.org/abs/2308.01825) + [DPO](https://arxiv.org/abs/2305.18290) (`v6`–`v9`):** Built a 400-task zero-contamination procedural mock-MCP simulator (covering `$__range` dashboard extensions, truncated-log LogQL traps, [OpenTelemetry (OTLP)](https://opentelemetry.io/docs/specs/otlp/) nanosecond traces, PromQL, and multi-signal [RCA](https://en.wikipedia.org/wiki/Root_cause_analysis)), collecting Apache-2.0 `Inkling-2-Mini` rollouts and training length-normalized DPO + SFT up to `max_seq=4096`. Under multi-trial [`k=3`](https://arxiv.org/abs/2406.12045) evaluation (`54` trials/model), **`v9-rft-dpo` (`49.98 MB` adapter, `4.89 GB` total)** became the **#1 local champion**: **`0.7979` Mean Reward (`+0.1001` vs. SFT `v3`), `54.9%` `Pass@1`, `33.3%` `Pass^3`, `0` exceptions**, led by `grafana_api` (`1.000`), `loki_query` (`0.866`), and `tempo_query` (`0.847`).
- **Matched-Footprint Architecture Showdown (`Qwen3-8B-4bit`):** Added exact KV prefix caching to `serve_mlx.py` (`92.6–92.9%` token cache hit rate) and tested both zero-shot (`4.62 GB`) and LoRA fine-tuned (`4.84 GB`) dense 4-bit `Qwen3-8B` through the exact same gateway, KB, and corpus. It topped out at `18.8%` `Pass@1` / `0.2030` Mean Reward (`13` timeouts), confirming **`Neutrino-2`'s compressed 26.4B looped MoE outperforms a matched-footprint dense 8B model by `+36.1 pp` `Pass@1` and `+0.5949` Mean Reward at `2.1×` speed**.

### Honest Verdict vs. `O11y-1 Flash`
At **`6–11×` smaller footprint** (`4.89 GB` local vs. `30.9–55.6 GB` cloud), **`Neutrino-2 + v9-rft-dpo`** achieves **`~82%` of `O11y-1 Flash`'s Mean Reward (`0.7979` vs. `0.9773`)** and matches it on `grafana_api` (`100%`), with `v7-rft-dpo` demonstrating **`77.8%` `Pass@3`** capability. It is a strong offline query and triage assistant — while still trailing on strict 3/3 consistency (`33.3%` vs. `83.3%` `Pass^3`), multi-panel dashboard JSON authoring (`0.576`), and complex multi-signal RCA (`45.5%` vs. `90.9%` on all 11 live investigations).

## Headline Benchmark Results (Apple M3 Pro, 36 GB RAM, macOS 27.2.1)

### Waves 14–15 — Multi-Trial `k=3` Live Docker `grafana/o11y-bench` v1.1 (54 Trials / Model)

Apples-to-apples multi-trial reliability comparison on the exact 18-task stratified slice (`k=3`, `54` trials/checkpoint, `--ctx 64k --kv auto`, `FERMION_CONV_CACHE_MAX_TOKENS=65536`, `--n-concurrent 2`, 25-chunk KB; Wave 15 adds `GW15A`: `compact_tempo_metrics=True` `-92.5%` + `max_tool_chars=48000`). Full per-task reliability matrix in [reports/o11y_bench_v1_1_k3_comparison.md](reports/o11y_bench_v1_1_k3_comparison.md).

| System | Adapter | **Pass@1 (54t)** | **Pass^3 (3/3)** | Pass@3 (>=1/3) | **Mean Reward** | Det Checks | Harbor Off. | 3/3 / Flaky / 0/3 | Avg Trial | Cached | Intra `pos=0` | 5xx | Exc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **O11y-1 Flash** *(cloud ref)* | — | 94.4% (51/54) | 83.3% (15/18) | — | 0.9773 *(0.9721 off.)* | 98.2% | 0.9721 | — | — | — | — | — | — |
| **Neutrino-2 + v9-rft-dpo s=0.25 + GW15A** *(k=3 champ!)* | **49.98 MB** | **54.9%** (28/51, *3 err*) | **33.3%** (6/18) | 66.7% (12/18) | **0.7979** *(+0.1001 vs v3!)* | 79.6% | 0.070 | **6** / 6 / 6 | 129.2s *(2.80×)* | **603/603** | 1 | **0** | **0** |
| **Neutrino-2 + v7-rft-dpo s=0.35 + KV-Safe RAG** | 49.98 MB | 50.0% (27/54) | 27.8% (5/18) | **77.8%** (14/18) | 0.7595 *(+0.0617 vs v3)* | 85.2% | 0.089 | 5 / 9 / **4** | 141.1s *(2.56×)* | **704/704** | 1 | **0** | 2 |
| **Neutrino-2 + v8-rft-dpo s=0.50 + KV-Safe RAG** | 49.98 MB | 47.1% (24/51, *3 err*) | **33.3%** (6/18) | 55.6% (10/18) | 0.7186 *(+0.0208 vs v3)* | 85.2% | 0.076 | **6** / **4** / 8 | **122.3s** *(2.95×)* | **638/638** | **0** | **0** | 1 |
| **Neutrino-2 + v7-rft-dpo s=0.35 + GW15A** *(t=0.1, W15A)* | 49.98 MB | 50.9% (27/53, *1 err*) | **33.3%** (6/18) | 66.7% (12/18) | 0.7001 | 81.5% | 0.061 | **6** / 6 / 6 | 132.5s *(2.73×)* | **834/834** | **0** | **0** | 3 |
| **Neutrino-2 + v3-r32 s=0.50 + KV-Safe RAG** | 49.98 MB | 50.0% (26/52, *2 err*) | **33.3%** (6/18) | 66.7% (12/18) | 0.6978 | **87.0%** | **0.091** | **6** / 6 / 6 | 126.9s *(2.85×)* | **690/690** | **0** | **0** | 1 |

> **Key `k=3` takeaways**: Across **270 live `k=3` Docker trials**, **every on-policy RFT+DPO checkpoint beat SFT `v3-r32` (`0.6978`)**. **`v9-rft-dpo s=0.25 + GW15A` (`49.98 MB`)** is the **#1 local `k=3` champion**: **`0.7979` Mean Reward (`+0.1001` vs `v3`, `+0.0384` vs `v7`), `54.9%` Pass@1, tied #1 `Pass^3` (`33.3%`), `0` Harbor exceptions across 54 trials (`list-services-traces 3/3 [1.0]`), `loki_query 0.866 (33.3% Pass^3)`, and `tempo_query 0.847`**. `GW15A` `compact_tempo_metrics=True` (`-92.5%`) eliminated `ContextWindowExceededError` across all 126 Wave 15 trials (`default temp` beat `t=0.1` by avoiding greedy repetition loops).

### Waves 5–6 & 8–13 — Live Docker `grafana/o11y-bench` v1.1 (Stratified 18-Task Subset, 3 × 6 Categories)

Scored against real ARM64 Grafana/Prometheus/Loki/Tempo/`mcp-grafana` Docker stacks using the calibrated zero-API-key `o11y_bench_local_judge.py` (**`93.2%` trial agreement / `97.4%` rubric agreement / `+0.0009` reward delta** on all 192 official `O11y-1 Flash` trials). Full 21-way analysis in [reports/o11y_bench_v1_1_comparison.md](reports/o11y_bench_v1_1_comparison.md) & [reports/perf_analysis.md](reports/perf_analysis.md).

| System | Footprint | Pass@1 | **Mean Reward** | **Det Checks** | `grafana_api` | `prometheus_query` | `tempo_query` | `investigation` | `dashboarding` | `loki_query` | Avg Wall / Trial |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **O11y-1 Flash** *(cloud ref, k=3, 54t)* | Proprietary cloud | **94.4%** (51/54) | **0.9773** *(off: 0.9721)* | **98.2%** | **100%** | 66.7% | **66.7%** | **100%** | **66.7%** | **100%** | Cloud |
| **Neutrino-2 + v3-fadapt s=0.50 + KV-Safe RAG** *(champion)* | **4.84 GB + 49.98 MB** | **66.7%** (12/18) | **0.8628** *(+0.1332)* | **88.9%** | **100%** | **100%** | 66.7% *(0.923)* | **66.7%** *(0.882)* | **33.3%** *(0.774)* | 33.3% | 134.7s *(2.68×)* |
| **Neutrino-2 + v4-r128 s=0.20 + KV-Safe RAG** *(#2, scale rescue)* | 4.84 GB + 199.80 MB | **66.7%** (12/18) | **0.8298** *(+0.1115)* | **88.9%** | **100%** | **100%** | **100%** *(1.000)* | 33.3% *(0.549)* | **33.3%** *(0.832)* | 33.3% | 154.9s *(2.33×)* |
| **Neutrino-2 + v7-rft-dpo s=0.35 + KV-Safe RAG** *(#3, W12 F2)* | **4.84 GB + 49.98 MB** | **66.7%** (12/18) | **0.8249** *(+0.1049 vs v6!)* | 83.3% | **100%** | **100%** | **100%** *(1.000)* | 33.3% *(0.565)* | 0.0% *(0.629)* | **66.7%** *(0.756)* | 153.1s *(2.36×, 0 exc)* |
| **Neutrino-2 + v5-r48 s=0.25 + KV-Safe RAG** *(#4, fastest RAG)* | 4.84 GB + 74.95 MB | 61.1% (11/18) | 0.8179 | 83.3% | **100%** | **100%** | 66.7% *(0.872)* | 33.3% *(0.766)* | **33.3%** *(0.774)* | 33.3% | 116.1s *(3.11×, 0 exc)* |
| **Neutrino-2 + v3-fadapt s=0.50** *(RAG=off)* | 4.84 GB + 49.98 MB | **66.7%** (12/18) | 0.7933 | 83.3% | **100%** | **100%** | 66.7% *(0.667)* | **66.7%** *(0.765)* | **33.3%** *(0.832)* | 33.3% | 150.8s *(2.40×)* |
| **Neutrino-2 + soup-svd64-norm1 (s=1.46) + RAG** *(W11 S1)* | 4.84 GB + 99.92 MB | 61.1% (11/18) | 0.7836 *(+0.0420)* | 83.3% | **100%** | **100%** | 66.7% *(0.872)* | **66.7%** *(0.765)* | **33.3%** *(0.801)* | 0.0% | 144.7s *(2.50×)* |
| **Neutrino-2 + WARP v3v7 (50/50 r=32) + RAG** *(W13)* | **4.84 GB + 49.98 MB** | 61.1% (11/18) | 0.7807 | **88.9%** | **100%** | 66.7% *(0.749)* | **100%** *(1.000)* | **66.7%** *(0.765)* | **33.3%** *(0.832)* | 0.0% | 143.9s *(2.51×, 0 exc)* |
| **Neutrino-2 + soup-svd64-norm1 (s=1.46, KB25) + RAG** *(W12 F1)* | 4.84 GB + 99.92 MB | 55.6% (10/18) | 0.7665 | 83.3% | **100%** | 66.7% *(0.749)* | **100%** *(1.000)* | **66.7%** *(0.882)* | 0.0% *(0.629)* | 0.0% | 126.3s *(2.86×, 0 exc)* |
| **Neutrino-2 + soup-svd64 (50/30/20)** *(RAG=off, W10)* | 4.84 GB + 99.92 MB | 55.6% (10/18) | 0.7550 | 77.8% | **100%** | 66.7% *(0.930)* | 66.7% *(0.667)* | 33.3% *(0.549)* | 0.0% *(0.629)* | **66.7%** *(0.756)* | 151.5s *(2.38×)* |
| **Neutrino-2 + soup-svd64 (50/30/20) + KV-Safe RAG** *(W10)* | 4.84 GB + 99.92 MB | 50.0% (9/18) | 0.7416 | 83.3% | **100%** | **100%** | 66.7% *(0.923)* | 33.3% *(0.648)* | 0.0% *(0.629)* | 0.0% | 177.2s *(2.04×, 0 exc)* |
| **Neutrino-2 + v2-fadapt s=0.25** *(RAG=off)* | 4.84 GB + 2.19 MB | 55.6% (10/18) | 0.7403 | 77.8% | **100%** | 33.3% | 66.7% *(0.872)* | **66.7%** *(0.765)* | 0.0% *(0.499)* | **66.7%** | 178.0s *(2.03×)* |
| **Neutrino-2 + KV-Safe RAG** | 4.84 GB | 55.6% (10/18) | 0.7296 | 77.8% | **100%** | 66.7% | 66.7% *(0.872)* | 33.3% *(0.648)* | 0.0% *(0.267)* | **66.7%** | 143.7s *(2.51×)* |
| **Neutrino-2 + v6-rft-dpo s=0.50 + RAG** *(W11 S3)* | 4.84 GB + 49.98 MB | 50.0% (9/18) | 0.7200 | 83.3% | **100%** | 33.3% *(0.745)* | 66.7% *(0.872)* | **66.7%** *(0.765)* | **33.3%** *(0.600)* | 0.0% | 139.4s *(2.59×, 0 exc)* |
| **Neutrino-2 + v4-r128 s=0.50 + KV-Safe RAG** | 4.84 GB + 199.80 MB | 44.4% (8/18) | 0.7183 | 83.3% | **100%** | 33.3% | 33.3% *(0.538)* | 33.3% *(0.648)* | **33.3%** *(0.774)* | 33.3% | 147.7s *(2.45×)* |
| **Neutrino-2 + WARP v3v7 (50/50 r=32)** *(RAG=off, W13)* | 4.84 GB + 49.98 MB | 50.0% (9/18) | 0.7079 | 72.2% | **100%** | **100%** | 33.3% *(0.538)* | 33.3% *(0.766)* | 0.0% *(0.536)* | 33.3% *(0.407)* | 127.5s *(2.83×, 0 exc)* |
| **Neutrino-2 + v4-r128 s=0.50** *(RAG=off)* | 4.84 GB + 199.80 MB | 50.0% (9/18) | 0.7038 | 77.8% | **100%** | 66.7% | 33.3% *(0.538)* | **66.7%** *(0.765)* | **33.3%** *(0.832)* | 0.0% | 141.6s *(2.55×)* |
| **Neutrino-2 + v5-r48 s=0.25** *(RAG=off)* | 4.84 GB + 74.95 MB | 50.0% (9/18) | 0.6541 | 72.2% | **100%** | 33.3% | 33.3% *(0.333)* | **66.7%** *(0.882)* | 0.0% *(0.397)* | **66.7%** | 137.2s *(2.63×)* |
| **Neutrino-2 + v8-rft-dpo s=0.50** *(RAG=off, W14B)* | 4.84 GB + 49.98 MB | 47.1% (8/17, *1 err*) | 0.6530 | 77.8% | **100%** | 0.0% *(0.619)* | **66.7%** *(0.667)* | 33.3% *(0.766)* | 0.0% *(0.130)* | **66.7%** *(0.667)* | 128.6s *(2.81×)* |
| **Neutrino-2 + v7-rft-dpo s=0.35** *(RAG=off, W12 F2)* | 4.84 GB + 49.98 MB | 38.9% (7/18) | 0.6376 | 77.8% | **100%** | 33.3% *(0.819)* | 33.3% *(0.538)* | 33.3% *(0.565)* | **33.3%** *(0.565)* | 0.0% | **107.9s** *(3.35×, 0 exc)* |
| **Neutrino-2 + v6-rft-dpo s=0.50** *(RAG=off, W11 S3)* | 4.84 GB + 49.98 MB | 44.4% (8/18) | 0.6138 | 77.8% | **100%** | 66.7% *(0.930)* | 33.3% *(0.538)* | 33.3% *(0.648)* | **33.3%** *(0.333)* | 0.0% | 109.9s *(3.29×, 0 exc)* |
| **Neutrino-2 + v3-r32 s=0.50 + Upgraded GW/KB** *(W11 S2 neg — reverted)* | 4.84 GB + 49.98 MB | 38.9% (7/18) | 0.5986 | 83.3% | **100%** | 66.7% *(0.759)* | 33.3% *(0.590)* | 33.3% *(0.682)* | 0.0% *(0.397)* | 0.0% | 138.1s *(2.62×)* |
| **Qwen3-8B-4bit (base) + GW15A** *(W16A, zero-shot)* | 4.62 GB | 18.8% (3/16, *2 err*) | 0.2488 | 72.2% | **100%** | 0.0% *(0.037)* | 0.0% *(0.111)* | 0.0% *(0.216)* | 0.0% *(0.000)* | 0.0% *(0.000)* | 214.0s *(92.9% KV, 8 exc)* |
| **Qwen3-8B-4bit-o11y + GW15A** *(W16B, LoRA ft)* | 4.84 GB | 18.8% (3/16, *2 err*) | 0.2030 | 72.2% | **100%** | 0.0% *(0.083)* | 0.0% *(0.000)* | 0.0% *(0.000)* | 0.0% *(0.000)* | 0.0% *(0.000)* | 275.3s *(92.6% KV, 13 exc)* |

> **Wave 12 highlights**: Scaling procedural on-policy RFT+DPO to **300 tasks / 5 pillars** (`53` pairs, **`71.7%` on-policy**, `30%` clean replay, `L15..L23`) propelled **`v7-rft-dpo s=0.35 + KV-Safe RAG`** up **`+16.7 pp` / `+0.1049` reward** vs. `v6-rft-dpo` — **tying the all-time `66.7%` Pass@1 record (`0.8249` reward, `0` exceptions)** and becoming the **first local model to hit `100%` on `grafana_api` + `prometheus_query` + `tempo_query` + `66.7%` `loki_query` simultaneously** (`RAG=off` set the **all-time speed record: `107.9s/trial`, `3.35×` speedup**). **`v3-r32 s=0.50 + KV-Safe RAG` (`0.8628`)** stays #1 overall champion.

### Wave 7 — Full 11/11 Live `investigation` (RCA) Ablation

Complete per-task breakdown in [reports/o11y_bench_v1_1_investigations_all11.md](reports/o11y_bench_v1_1_investigations_all11.md): **`Neutrino-2 + v3-fadapt s=0.50 + KV-Safe RAG`** (`4.84 GB + 49.98 MB`) lifted 11/11 `investigation` Pass@1 **`+9.1 pp`** (`36.4% [4/11] → 45.5% [5/11]`, Mean Reward `0.6823 → 0.6864`; **4 major wins** up to `+0.833`) vs. `KV-Safe RAG` alone (`36.4%`, `100%` det checks; cloud `O11y-1 Flash`: `90.9%` / `0.9820` official).

### Waves 1–4, 6 & 8–10 — Local Deterministic Suite (24 Tasks, 79 Checks)

24 text-only eval tasks across 6 categories (`promql`, `logql`, `traceql`, `dashboards`, `incident_rca`, `error_recovery`), **79 deterministic checks**, `k=1`, `max_steps=8`, `temperature=0.0`. Full Wave 1–10 analysis in [reports/comparison.md](reports/comparison.md).

### Wave 10 — `.fadapt` LoRA Weight Merging / Model Souping (`v3 + v4 + v5`, zero retraining)

Merged via `fadapt_tool.py merge` (`concat`, QR-`svd`, and `ties-svd`; synced to **[ncwade/neutrino2-tools](https://github.com/ncwade/neutrino2-tools)** `aa3bff4`):

| Run (24-task local) | Method & Rank | Size | Pass@1 | Checks | Err Rec | Avg Latency | tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **W10: soup-svd64 (50/30/20)** | `svd`, `r=64` (`97.03%` energy) | **99.92 MB** | **79.2%** (19/24) | **91.1%** (72/79) | 90.9% (10/11) | 22.40s | **26.6** |
| W10: soup-exact (50/30/20) | `concat`, `r=208` (exact) | 324.65 MB | **79.2%** (19/24) | 89.9% (71/79) | **100%** (9/9) | 32.67s | 17.4 |
| W10: soup-ties64 (45/30/25) | `ties-svd`, `r=64`, `d=0.5` | **99.92 MB** | 75.0% (18/24) | 89.9% (71/79) | 88.9% (8/9) | **21.40s** | 26.5 |

### Wave 9 — `v4-r128` Low-Scale Sweep & Regularized `v5-r48` (`74.95 MB`, `AdamW(wd=0.05)`, 0% procedural)

| Run (24-task local) | Scale | Pass@1 | Checks | Err Rec | Trunc. | PromQL | LogQL | TraceQL | Dash | RCA | Err Tasks | Avg Latency | tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **W9: v4-r128 s=0.20** | **`0.20`** | **83.3%** (20/24) | **92.4%** (73/79) | 94.4% (17/18) | **0** | 75% | 75% | **100%** | 50% | **100%** | **100%** | 27.62s | 23.8 |
| W9: v4-r128 s=0.15 | `0.15` | **83.3%** (20/24) | 87.3% (69/79) | **100%** (12/12) | **0** | 75% | **100%** | **100%** | 50% | 75% | **100%** | 26.38s | 25.2 |
| W9: v4-r128 s=0.10 | `0.10` | 75.0% (18/24) | 88.6% (70/79) | **100%** (15/15) | **0** | 75% | 75% | **100%** | 25% | 75% | **100%** | 27.24s | 25.2 |
| **W9: v5-r48 s=0.25** | **`0.25`** | 79.2% (19/24) | 88.6% (70/79) | 66.7% (10/15) | **0** | 75% | 75% | **100%** | 50% | 75% | **100%** | 22.18s | **26.6** |
| W9: v5-r48 s=0.50 | `0.50` | 79.2% (19/24) | 86.1% (68/79) | 71.4% (15/21) | **0** | 75% | 75% | **100%** | 50% | 75% | **100%** | **19.84s** | 26.1 |

> **Wave 9 takeaways**: Dialing `v4-r128` down to **`s=0.20`** rescued live performance (**`+22.3 pp` / `+0.1115` reward**, **first 100% Tempo local model**, beat `v3-r32` on `dashboarding`, only 1 `600s` timeout from beating champion!). Regularized **`v5-r48`** hit the **all-time fastest live speed (`116.1s/trial`, `3.11×`, `0` exceptions)** with RAG, and **doubled `loki_query` (`66.7% / 0.756`)** without RAG. **`v3-r32 s=0.50 + KV-Safe RAG` (`49.98 MB`)** stays #1 overall (`0.8628`).

### Wave 8 — Full-Depth `r=128` External Corpus (`v4-r128` `.fadapt`, `199.80 MB`, 0% procedural)

Trained on **11,292** clean external examples (`PromQL`, `Loki/LogQL`, `Dashboards`, `TraceQL`, `CNCF Docs`, `Hermes` replay; `99.88M` trainable params, `val_loss: 1.3160 → 0.2570`):

| Run (24-task local) | Scale | Pass@1 | Checks | Err Recovery | Trunc. | PromQL | LogQL | TraceQL | Dash | RCA | Err Tasks | Avg Latency | tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **W8: Neutrino-2 (+v4-r128 s=0.50)** | **`0.50`** | **83.3%** (20/24) | **92.4%** (73/79) | **100.0%** (9/9) | **0** | 75% | 75% | **100%** | 50% | **100%** | **100%** | 23.20s | 24.7 |
| **W8: Neutrino-2 (+v4-r128 s=0.25)** | `0.25` | 79.2% (19/24) | 89.9% (71/79) | **100.0%** (11/11) | **0** | 75% | 75% | **100%** | 50% | 75% | **100%** | 25.77s | 23.3 |

> **Key Wave 8 lesson**: Scaling LoRA rank to `r=128` (`99.88M` params) lifted offline 24-task Pass@1 (**`75.0% → 83.3%`**) but **overfit** (`train_loss` hit `0.0006–0.0008`), causing **+40% more tool calls** and missed exact numeric reporting on live `grafana/o11y-bench` v1.1 (`0.7183` vs. **`v3-r32 s=0.50 + KV-Safe RAG` champion `0.8628`**). Lower-rank `r=32` (`49.98 MB`) generalized dramatically better live.

### Wave 4 — Blind-OOD External Real-World `v2` `.fadapt` (`--max-tokens 2048`, 0% procedural MCP templates)

Trained exclusively on permissive external corpora (`PromQL-Repair-10K` `cc-by-4.0`, `Grafana-Community-Dashboards` `cc0-1.0`, `StarsMakeGalaxy` `apache-2.0`, `hermes-function-calling-v1` `apache-2.0` replay; `rmems` skipped; **583** eval + **16** `o11y-bench` contamination drops → **0** leaks):

| Run (v2 Real-World External) | Scale | Pass@1 | Checks | Err Recovery | KV Cache Hits | 2048 Trunc. | PromQL | LogQL | TraceQL | Dash | RCA | Err Tasks | Avg Latency | tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **W4: Neutrino-2 (+v2-fadapt s=0.25)** | **`0.25`** | **83.3%** (20/24) | **92.4%** (73/79) | 92.3% (12/13) | 98.3% (119/121) | **0** | 75% | 75% | **100%** | 50% | **100%** | **100%** | 24.05s | 29.1 |
| **W4: Neutrino-2 (+v2-fadapt s=0.25 +KV-Safe RAG)** | `0.25` + RAG | **83.3%** (20/24) | 87.3% (69/79) | **100.0%** (9/9) | 62.8% (71/113) | **0** | **100%** | 75% | **100%** | 75% | 50% | **100%** | 41.36s | 15.3 |
| **W4: Neutrino-2 (+v2-fadapt s=0.50)** | `0.50` | 79.2% (19/24) | 88.6% (70/79) | **100.0%** (16/16) | **98.4%** (121/123) | **0** | 75% | 75% | **100%** | 50% | 75% | **100%** | **22.51s** | 29.1 |

### Wave 2 & 3 — `v1` Procedural `.fadapt` Scale Sweep & KV-Safe RAG (`--max-tokens 2048`)

| Run | `.fadapt` Scale | Pass@1 | Checks | Err Recovery | KV Cache Hits | 2048 Trunc. | PromQL | LogQL | TraceQL | Dash | RCA | Err Tasks | Avg Latency | tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **W3: Neutrino-2 (+fadapt s=0.50 +KV-Safe RAG)** | `0.50` + RAG | **91.7%** (22/24) | 93.7% (74/79) | **100.0%** (13/13) | 61.1% (69/113) | **0** | **100%** | 75% | **100%** | **100%** | **75%** | **100%** | 44.44s | 15.6 |
| **W2-B: Neutrino-2 (+KV-Safe RAG)** | `0.00` + RAG | **91.7%** (22/24) | **96.2%** (76/79) | **100.0%** (11/11) | 62.4% (73/117) | **0** | **100%** | 75% | **100%** | **100%** | **75%** | **100%** | 45.51s | 16.2 |
| **W3: Neutrino-2 (+fadapt s=0.50)** | **`0.50`** | **83.3%** (20/24) | **88.6%** (70/79) | **100.0%** (10/10) | 98.4% (121/123) | **0** | 75% | **100%** | **100%** | 50% | **75%** | **100%** | 21.26s | 29.6 |
| **W3: Neutrino-2 (+fadapt s=0.25)** | `0.25` | 79.2% (19/24) | **88.6%** (70/79) | **100.0%** (14/14) | 98.3% (119/121) | **0** | 75% | 75% | **100%** | 50% | **75%** | **100%** | 21.92s | 29.3 |
| **W2-A: Neutrino-2 (raw, 2048)** | `0.00` | 79.2% (19/24) | 86.1% (68/79) | 93.8% (15/16) | **99.2%** (117/118) | **0** | 75% | 75% | **100%** | 50% | **75%** | **100%** | **20.90s** | 29.9 |
| **W2-D: Neutrino-2 (+fadapt s=2.0 +KV-Safe RAG)** | `2.00` + RAG | 37.5% (9/24) | 51.9% (41/79) | 90.0% (9/10) | 54.8% (40/73) | 11 | 0% | 25% | 50% | 25% | 50% | 75% | 42.65s | 29.5 |
| **W2-C: Neutrino-2 (+fadapt s=2.0)** | `2.00` | 25.0% (6/24) | 40.5% (32/79) | 50.0% (4/8) | 97.1% (67/69) | 12 | 0% | 25% | 0% | 0% | **75%** | 50% | 30.02s | **43.7** |

### Wave 1 — Baseline Comparison (`--max-tokens 1024`, Pure-Attention Qwen3 vs. Neutrino-2)

| Model | Disk Size (GB / GiB) | Pass@1 | Checks | Err Recovery | PromQL | LogQL | TraceQL | Dash | RCA | Err Tasks | Avg Latency | tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Neutrino-2 (raw, 1024)** | 4.84 GB / 4.51 GiB *(+0.14 draft)* | **75.0%** (18/24) | **86.1%** (68/79) | **100.0%** (10/10) | 75% | **75%** | **100%** | **25%** | **75%** | **100%** | 21.92s | 30.6 |
| **Neutrino-2 (+RAG v1, 1024)** | 4.84 GB / 4.51 GiB *(+0.14 draft)* | 70.8% (17/24) | 81.0% (64/79) | 91.7% (11/12) | **100%** | **75%** | **100%** | **25%** | 25% | **100%** | 69.53s | 9.2 |
| **Qwen3-1.7B-4bit (base)** | 0.984 GB / 0.916 GiB | 12.5% (3/24) | 29.1% (23/79) | 12.5% (5/40) | 25% | 0% | 25% | 0% | 0% | 25% | 17.62s | 28.3 |
| **Qwen3-1.7B-O11y-4bit (ft)** | 0.980 GB / 0.912 GiB | 4.2% (1/24) | 21.5% (17/79) | 5.4% (4/74) | 0% | 0% | 25% | 0% | 0% | 0% | 17.50s | 24.6 |
| **Qwen3-1.7B-O11y-4bit (ft+RAG v1)** | 0.980 GB / 0.912 GiB | 4.2% (1/24) | 21.5% (17/79) | 17.1% (6/35) | 0% | 0% | 25% | 0% | 0% | 0% | 20.95s | 16.9 |
| **Qwen3-0.6B-O11y-4bit (ft)** | 0.347 GB / 0.323 GiB | 0.0% (0/24) | 13.9% (11/79) | 24.7% (24/97) | 0% | 0% | 0% | 0% | 0% | 0% | 19.70s | 37.0 |
| **Qwen3-0.6B-4bit (base)** | 0.351 GB / 0.327 GiB | 0.0% (0/24) | 12.7% (10/79) | 0.0% (0/41) | 0% | 0% | 0% | 0% | 0% | 0% | 3.72s | 85.5 |

**Key takeaways:**
- **`Neutrino-2 + KV-Safe RAG Gateway`** hit **91.7% Pass@1 (22/24)** and **96.2% checks (76/79)** with **100%** on PromQL, TraceQL, Dashboards, and Error Recovery (+ **100% tool-error recovery**).
- **Cross-trained `.fadapt` LoRA (`s=0.50`, zero retraining!)** eliminated all `2,048`-token truncations seen at `s=2.0`, lifting raw **Neutrino-2** from **79.2% → 83.3% Pass@1 (20/24)** with **100% LogQL/TraceQL/Error Recovery** at `21.26s` latency (`98.4%` KV cache hits), and tying **`91.7% (22/24)`** with KV-Safe RAG.
- **KV-prefix-safe RAG** lifted `Fermion-KV (Balanced)` prefix cache hits **12.2×** (`5.1% → 62.4%`) and cut RAG latency by **34.5%** (`69.53s → 45.51s`).
- **Qwen3.5 GatedDeltaNet caveat**: `mlx-community/Qwen3.5-0.8B-4bit` hits Metal OOM at 2 tok/s during LoRA backward in `mlx_lm 0.32.2` due to unrolled sequential `gated_delta_ops` fallback; Track 2 uses pure-attention Apache-2.0 Qwen3 models (`0.6B`/`1.7B`) and text-only `Inkling-2-Mini-MLX-4bit`.

## Repository Layout

```text
src/neutrino_o11y/
  gateway/      # Observability KB (incl. dashboard checklist & RCA stop rule),
                # KV-prefix-safe hybrid BM25 RAG + trailing recovery hints,
                # <think>/tool-call normalizer, JSONL+ATIF-v1.7 logger, FastAPI proxy (:8080)
  grading/      # Deterministic PromQL/LogQL/TraceQL/Dashboard/live-stack checks,
                # MockGrafanaMCP (11 tools), 24 eval tasks (79 checks), harness CLI
  training/     # Clean synthetic trajectories (720 rows, 0 leakage, Fermion §4.1 compliant),
                # dataset_prep, mlx_lora, inkling2_lora (text-only VJP-safe), serve_mlx (:8001)
research/neutrino2_format/  # FV51MAC1/FERMV510 specs + inspector, FADAPT01 spec + from-peft/from-mlx tool
scripts/                    # setup_env.sh, run_neutrino2.sh, run_mlx_experiment.sh, run_o11y_bench_local.sh
tests/                      # 47 unit + integration tests (format_re, gateway, grading, integration, training)
reports/                    # comparison.md, o11y_bench_v1_1_comparison.md, perf_analysis.md, JSON/MD reports
```

## Quickstart & Exact Reproduction

Requires Python 3.14 on Apple Silicon (e.g., `/opt/homebrew/bin/python3.14`; Python 3.15 breaks `fermion-research`).

```bash
./scripts/setup_env.sh
.venv/bin/pytest -v   # 47 passed

# Best config: Neutrino-2 + KV-Safe Observability RAG Gateway (91.7% Pass@1)
./scripts/run_neutrino2.sh
.venv/bin/python -m neutrino_o11y.grading.harness \
  --base-url http://127.0.0.1:8080/v1 --model neutrino-2 --api-key local \
  --label "W2-B: Neutrino-2 (+KV-Safe RAG)" --k 1 --max-steps 8 --max-tokens 2048 \
  --output reports/w2_neutrino2_rag.json --markdown-output reports/w2_neutrino2_rag.md

# Serve Neutrino-2 with winning .fadapt adapter (s=0.50 -> 83.3% raw / 91.7% +KV-Safe RAG)
.venv/bin/fermion serve neutrino-2 --adapter artifacts/adapters/neutrino2-o11y-s050.fadapt \
  --host 127.0.0.1 --port 8000 --ctx 32k --kv auto

# Live Docker grafana/o11y-bench against http://host.docker.internal:8080/v1
curl -s "http://127.0.0.1:8080/health?deep=true"
./scripts/run_o11y_bench_local.sh
```

## License & Attribution

- Original code and documentation in this repository are licensed under **Apache-2.0**.
- **Neutrino-2** weights, runtime, and format are owned by **Fermion Research** and governed by the **Fermion Community License 1.1** (weights are stored externally at `~/.fermion/models/` and never committed).
- **Fermion Community License 1.1 §4.1**: All Qwen3 and `Inkling-2-Mini` fine-tuning data under `data/synth_o11y/` is 100% procedurally generated (`synthetic_procedural_o11y_v1`). Zero Neutrino-2 outputs were used to train or distill any non-Derivative model.
- **Anti-leakage**: Zero collisions across eval services (`checkout`, `payments`, `inventory`, `api-gateway`), pods, namespaces, metrics, UIDs, trace IDs, alerts, timestamps, and 8-gram prompts.
