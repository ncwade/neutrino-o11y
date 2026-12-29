# neutrino-o11y

A **4.89 GB** local Apple-Silicon observability agent built by specializing [Neutrino-2](https://www.fermionresearch.com/research/neutrino-2/) with custom-trained [LoRA](https://arxiv.org/abs/2106.09685) adapters and a fast local gateway. Everything is evaluated on real [Docker](https://www.docker.com/) [grafana/o11y-bench](https://github.com/grafana/o11y-bench) v1.1 stacks (Grafana, [Prometheus](https://prometheus.io/), [Loki](https://grafana.com/oss/loki/), and [Tempo](https://grafana.com/oss/tempo/)) with **zero external API keys**.

Standalone container inspector and adapter conversion/merging tools live at **[ncwade/neutrino2-tools](https://github.com/ncwade/neutrino2-tools)**.

---

## Results at a Glance

Measured on an Apple M3 Pro (36 GB unified RAM) across an 18-task slice of `grafana/o11y-bench` v1.1 (3 tasks per category). Where marked `k=3`, each task was run **3 times** (54 trials per model) to separate reliable performance from single-run luck.

### Model Comparison

| Model | Total Size | Overall Score | Full Pass Rate | 3-for-3 Reliability | Avg Time / Task | Crashes / Timeouts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Grafana O11y-1 Flash** *(cloud baseline, k=3)* | ~31–56 GB | 97.7% *(97.2% off.)* | 94.4% | 83.3% | Cloud | 0 |
| **Neutrino-2 + v9 RL adapter** *(best local, k=3)* | **4.89 GB** | **79.8%** | **54.9%** | **33.3%** | **129s** | **0** |
| **Neutrino-2 + v3 SFT adapter** *(textbook-trained, k=3)* | 4.89 GB | 69.8% | 50.0% | 33.3% | 127s | 1 |
| **Neutrino-2 base + RAG** *(no adapter, k=1)* | 4.84 GB | 73.0% | 55.6% | — | 144s | 0 |
| **Qwen3-8B 4-bit (fine-tuned)** *(same-size rival, k=1)* | 4.84 GB | 20.3% | 18.8% | — | 275s | 13 |

- **Overall Score** = partial-credit Mean Reward across all deterministic checks and rubric items.
- **Full Pass Rate** = [`Pass@1`](https://arxiv.org/abs/2406.12045) (all checks passed on a single attempt).
- **3-for-3 Reliability** = [`Pass^3`](https://arxiv.org/abs/2406.12045) (passed all 3 attempts on the same task).

### Score by Skill Area (`k=3` Overall Score)

| Skill Area | Grafana O11y-1 Flash *(~31–56 GB cloud)* | Neutrino-2 + v9 *(4.89 GB local)* |
| --- | ---: | ---: |
| Grafana API | 100.0% | **100.0%** |
| Log Queries ([LogQL](https://grafana.com/docs/loki/latest/query/)) | 100.0% | **86.6%** |
| Trace Queries ([TraceQL](https://grafana.com/docs/tempo/latest/traceql/)) | 97.4% | **84.7%** |
| Incident Investigation ([RCA](https://en.wikipedia.org/wiki/Root_cause_analysis)) | 100.0% | **77.2%** |
| Metric Queries ([PromQL](https://prometheus.io/docs/prometheus/latest/querying/basics/)) | 95.7% | 67.1% |
| Dashboard Authoring | 93.2% | 57.6% |

At **6–11× smaller size** (`4.89 GB` vs. `31–56 GB`), `Neutrino-2 + v9` reaches ~82% of `O11y-1 Flash`'s overall score and outperforms a matched-size dense 8B model by nearly `4×` (`79.8%` vs. `20.3%`), while still trailing the cloud baseline on 3-for-3 consistency (`33.3%` vs. `83.3%`) and multi-panel dashboard editing (`57.6%`). On an alternate RL checkpoint (`v7`), [`Pass@3`](https://arxiv.org/abs/2406.12045) (passing at least 1 of 3 attempts) reached **77.8%**.

---

## How It Works & What We Tested

- **Base model & custom `.fadapt` adapters:** [Neutrino-2](https://www.fermionresearch.com/research/neutrino-2/) packs a 26.4B [looped](https://arxiv.org/abs/2502.05171) [Mixture-of-Experts (MoE)](https://en.wikipedia.org/wiki/Mixture_of_experts) model into `4.84 GB` via sub-2-bit [quantization](https://huggingface.co/docs/optimum/concept_guides/quantization). We documented its `FV51MAC1` container and `FADAPT01` (`.fadapt`) binary [LoRA](https://arxiv.org/abs/2106.09685) format ([`mmap`](https://en.wikipedia.org/wiki/Mmap)-loaded, 8 hook points × 24 layers, up to rank 256) in **[ncwade/neutrino2-tools](https://github.com/ncwade/neutrino2-tools)**, and trained ~50 MB adapters in [MLX](https://github.com/ml-explore/mlx) on the [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) `Inkling-2-Mini` twin so they load directly onto `Neutrino-2`.
- **Deterministic local grading:** A 24-task offline mock-[MCP](https://modelcontextprotocol.io/) suite (`79` checks) plus a zero-API-key grader for `grafana/o11y-bench` v1.1 calibrated against all 192 official `O11y-1 Flash` trials (`93.2%` trial agreement, `97.4%` rubric agreement, `+0.0009` reward delta). Automated anti-contamination checks block any overlap between training data and evaluation tasks.
- **Prefix-stable gateway & payload compaction:** Moving hybrid [BM25](https://en.wikipedia.org/wiki/Okapi_BM25) [RAG](https://arxiv.org/abs/2005.11401) from the system prompt into the first user turn preserves the ~25.6K-token [KV cache](https://huggingface.co/docs/transformers/kv_cache) prefix across turns. [Idempotent](https://en.wikipedia.org/wiki/Idempotence) time-series compactors shrink [Prometheus](https://prometheus.io/) (`-88.5%`) and [Tempo](https://grafana.com/oss/tempo/) metrics (`-92.5%`), cutting trial latency `~3×` (`361s → 129s`) and eliminating `65,536`-token context-overflow crashes.
- **Training & merging methods compared:**
  - **[SFT](https://huggingface.co/docs/trl/sft_trainer) (`v1`–`v5`):** Curated external [PromQL](https://prometheus.io/docs/prometheus/latest/querying/basics/), [LogQL](https://grafana.com/docs/loki/latest/query/), [TraceQL](https://grafana.com/docs/tempo/latest/traceql/), and dashboard datasets with [AdamW](https://arxiv.org/abs/1711.05101) weight decay. Higher rank (`r=128`, ~200 MB) overfit until rescued without retraining by lowering the LoRA inference scale (`0.50 → 0.20`).
  - **Zero-retraining LoRA merging (`fadapt_tool.py merge`):** Implemented exact rank concatenation, thin-QR [SVD](https://en.wikipedia.org/wiki/Singular_value_decomposition), [TIES-Merging](https://arxiv.org/abs/2306.01708), norm-matched rescaling, and collinear [WiSE-FT](https://arxiv.org/abs/2109.01903)/[WARP](https://arxiv.org/abs/2406.10200) interpolation (`>99.99%` [Frobenius energy](https://en.wikipedia.org/wiki/Matrix_norm#Frobenius_norm) at `r=32`). Clean for blending strengths, though it did not beat the best single checkpoint.
  - **Iterative on-policy [RFT](https://arxiv.org/abs/2308.01825) + [DPO](https://arxiv.org/abs/2305.18290) (`v6`–`v9`):** Built a 400-task zero-contamination procedural mock-MCP simulator (including `$__range` dashboards, truncated-log LogQL traps, [OpenTelemetry (OTLP)](https://opentelemetry.io/docs/specs/otlp/) nanosecond traces, PromQL, and multi-signal [RCA](https://en.wikipedia.org/wiki/Root_cause_analysis)). Training on Apache-2.0 `Inkling-2-Mini` rollouts up to `max_seq=4096` delivered our largest live improvement (`+10.0` score points at `k=3` over SFT `v3`).
  - **Matched-size rival check (`Qwen3-8B-4bit`):** Added exact KV prefix caching to `serve_mlx.py` (`92.6–92.9%` token cache hit rate). Both zero-shot (`4.62 GB`) and LoRA fine-tuned (`4.84 GB`) dense 4-bit `Qwen3-8B` topped out at `18.8%` Pass@1 / `20.3%` overall score (`8–13` timeouts), confirming `Neutrino-2`'s looped-MoE architecture outperforms a matched-size dense 8B model by a wide margin.

---

## Detailed Benchmark Reports

All wave-by-wave tables, per-task matrices, and profiling traces are kept in `reports/`:

- [reports/o11y_bench_v1_1_k3_comparison.md](reports/o11y_bench_v1_1_k3_comparison.md) — Multi-trial `k=3` leaderboard (`O11y-1 Flash`, `v3`, `v7`, `v8`, `v9`) and per-task reliability matrix
- [reports/o11y_bench_v1_1_comparison.md](reports/o11y_bench_v1_1_comparison.md) — Full `k=1` live Docker comparison across all waves plus the `Qwen3-8B-4bit` showdown
- [reports/o11y_bench_v1_1_investigations_all11.md](reports/o11y_bench_v1_1_investigations_all11.md) — All 11/11 live incident investigation tasks
- [reports/comparison.md](reports/comparison.md) — 24-task local deterministic suite (Waves 1–16)
- [reports/perf_analysis.md](reports/perf_analysis.md) — KV-cache hit rate and proxy speedup profiling

---

## Repository Layout

```text
src/neutrino_o11y/
  gateway/      # Observability KB (25 chunks), KV-prefix-safe BM25 RAG + recovery hints,
                # Prometheus & Tempo metrics compactors, normalizer, FastAPI proxy (:8080)
  grading/      # Deterministic PromQL/LogQL/TraceQL/Dashboard/RCA checks,
                # 24-task offline suite, calibrated local judge, 400-task procedural env
  training/     # External corpus loader w/ anti-contamination guard, MLX LoRA trainer
                # (SFT + RFT/DPO on Inkling-2-Mini), KV-cached serve_mlx (:8001)
research/neutrino2_format/  # FV51MAC1/FERMV510 specs + inspector, FADAPT01 tool (convert/merge)
scripts/                    # setup_env.sh, run_neutrino2.sh, run_mlx_experiment.sh, run_o11y_bench_local.sh
tests/                      # 72 unit + integration tests
reports/                    # Full Markdown/JSON benchmark reports
```

## Quickstart

Requires Python 3.14 on Apple Silicon (e.g., `/opt/homebrew/bin/python3.14`; Python 3.15 is incompatible with `fermion-research`).

```bash
./scripts/setup_env.sh
.venv/bin/pytest -v   # 72 passed

# Serve Neutrino-2 with the best local adapter (v9-rft-dpo, 4.89 GB total)
.venv/bin/fermion serve neutrino-2 --adapter artifacts/adapters/neutrino2-o11y-v9-rft-dpo-s025.fadapt \
  --host 127.0.0.1 --port 8000 --ctx 64k --kv auto

# Start the KV-safe Observability RAG Gateway (:8080 -> :8000)
./scripts/run_neutrino2.sh
curl -s "http://127.0.0.1:8080/health?deep=true"

# Run the 24-task offline deterministic suite
.venv/bin/python -m neutrino_o11y.grading.harness \
  --base-url http://127.0.0.1:8080/v1 --model neutrino-2 --api-key local \
  --label "Neutrino-2 v9" --k 1 --max-steps 8 --max-tokens 2048 \
  --output reports/local_eval.json --markdown-output reports/local_eval.md

# Run live Docker grafana/o11y-bench against http://host.docker.internal:8080/v1
./scripts/run_o11y_bench_local.sh
```

## License & Attribution

- Original code and documentation in this repository are licensed under **Apache-2.0**.
- **Neutrino-2** weights, runtime, and format are owned by **Fermion Research** and governed by the **Fermion Community License 1.1** (weights live externally at `~/.fermion/models/` and are never committed).
- **Fermion Community License 1.1 §4.1:** Zero Neutrino-2 outputs were used to train or distill any model or adapter; all rollouts used Apache-2.0 `Inkling-2-Mini`.
- **Anti-leakage:** Automated filters enforce zero overlap with eval services, metrics, UIDs, trace IDs, alerts, timestamps, and `grafana/o11y-bench` task specs.
