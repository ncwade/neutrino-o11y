# neutrino-o11y

Local Apple Silicon observability agent running in 4.89 GB of memory using [Neutrino-2](https://www.fermionresearch.com/research/neutrino-2/), [LoRA](https://arxiv.org/abs/2106.09685) adapters, and a local RAG and payload-compaction proxy. Evaluated against [Docker](https://www.docker.com/) [grafana/o11y-bench](https://github.com/grafana/o11y-bench) v1.1 stacks (Grafana, [Prometheus](https://prometheus.io/), [Loki](https://grafana.com/oss/loki/), and [Tempo](https://grafana.com/oss/tempo/)) with zero external API keys.

Standalone container inspection and adapter conversion/merging tools are in [ncwade/neutrino2-tools](https://github.com/ncwade/neutrino2-tools).

## Benchmark Results

Measured on an Apple M3 Pro (36 GB unified RAM) across an 18-task slice of `grafana/o11y-bench` v1.1 (3 tasks per category). Where marked `k=3`, each task ran 3 times (54 trials per model).

### Model Comparison

| Model | Total Size | Overall Score | Full Pass Rate | 3-for-3 Reliability | Avg Time / Task | Crashes / Timeouts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grafana O11y-1 Flash (cloud baseline, k=3) | ~31–56 GB | 97.7% (97.2% off.) | 94.4% | 83.3% | Cloud | 0 |
| Neutrino-2 + v9 RL adapter (local, k=3) | 4.89 GB | 79.8% | 54.9% | 33.3% | 129s | 0 |
| Neutrino-2 + v3 SFT adapter (local, k=3) | 4.89 GB | 69.8% | 50.0% | 33.3% | 127s | 1 |
| Neutrino-2 base + RAG (no adapter, k=1) | 4.84 GB | 73.0% | 55.6% | N/A | 144s | 0 |
| Qwen3-8B 4-bit (fine-tuned, local, k=1) | 4.84 GB | 20.3% | 18.8% | N/A | 275s | 13 |

- `Overall Score`: partial-credit Mean Reward across all deterministic checks and rubric items.
- `Full Pass Rate`: [`Pass@1`](https://arxiv.org/abs/2406.12045) (all checks passed on a single attempt).
- `3-for-3 Reliability`: [`Pass^3`](https://arxiv.org/abs/2406.12045) (passed all 3 attempts on the same task).

### Score by Skill Area (`k=3` Overall Score)

| Skill Area | Grafana O11y-1 Flash (~31–56 GB cloud) | Neutrino-2 + v9 (4.89 GB local) |
| --- | ---: | ---: |
| Grafana API | 100.0% | 100.0% |
| Log Queries ([LogQL](https://grafana.com/docs/loki/latest/query/)) | 100.0% | 86.6% |
| Trace Queries ([TraceQL](https://grafana.com/docs/tempo/latest/traceql/)) | 97.4% | 84.7% |
| Incident Investigation ([RCA](https://en.wikipedia.org/wiki/Root_cause_analysis)) | 100.0% | 77.2% |
| Metric Queries ([PromQL](https://prometheus.io/docs/prometheus/latest/querying/basics/)) | 95.7% | 67.1% |
| Dashboard Authoring | 93.2% | 57.6% |

On an alternate RL checkpoint (`v7`), [`Pass@3`](https://arxiv.org/abs/2406.12045) (at least 1 of 3 attempts passing) was 77.8%. Compared with `O11y-1 Flash` (6–11× larger), `Neutrino-2 + v9` achieves ~82% of the overall score (~4× the fine-tuned `Qwen3-8B` 4-bit score), with the main gaps in 3-for-3 consistency (33.3% vs. 83.3%) and dashboard authoring (57.6%).

## Architecture & Methods

### Base Model and `.fadapt` Adapters

[Neutrino-2](https://www.fermionresearch.com/research/neutrino-2/) is a 26.4B [looped](https://arxiv.org/abs/2502.05171) [Mixture-of-Experts (MoE)](https://en.wikipedia.org/wiki/Mixture_of_experts) model compressed to `4.84 GB` via sub-2-bit [quantization](https://huggingface.co/docs/optimum/concept_guides/quantization). Its `FV51MAC1` container and `FADAPT01` (`.fadapt`) binary [LoRA](https://arxiv.org/abs/2106.09685) format ([`mmap`](https://en.wikipedia.org/wiki/Mmap)-loaded, 8 hook points × 24 layers, up to rank 256) are documented in [ncwade/neutrino2-tools](https://github.com/ncwade/neutrino2-tools). Adapters (~50 MB) are trained in [MLX](https://github.com/ml-explore/mlx) on the [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) `Inkling-2-Mini` twin and loaded directly onto `Neutrino-2`.

### Deterministic Local Grading

Offline evaluation uses a 24-task mock-[MCP](https://modelcontextprotocol.io/) suite (`79` checks). Live `grafana/o11y-bench` v1.1 runs use a zero-API-key local grader calibrated against all 192 official `O11y-1 Flash` trials (`93.2%` trial agreement, `97.4%` rubric agreement, `+0.0009` reward delta). Automated anti-contamination checks reject overlap between training data and evaluation tasks.

### Prefix-Stable Gateway and Payload Compaction

Moving hybrid [BM25](https://en.wikipedia.org/wiki/Okapi_BM25) [RAG](https://arxiv.org/abs/2005.11401) from the system prompt into the first user turn preserves the ~25.6K-token [KV cache](https://huggingface.co/docs/transformers/kv_cache) prefix across turns. [Idempotent](https://en.wikipedia.org/wiki/Idempotence) time-series compactors reduce [Prometheus](https://prometheus.io/) (`-88.5%`) and [Tempo](https://grafana.com/oss/tempo/) metrics (`-92.5%`) payload sizes, cutting trial latency ~3× (`361s` to `129s`) and eliminating `65,536`-token context-overflow crashes.

### Training and Merging Experiments

- [SFT](https://huggingface.co/docs/trl/sft_trainer) (`v1`–`v5`): trained on external [PromQL](https://prometheus.io/docs/prometheus/latest/querying/basics/), [LogQL](https://grafana.com/docs/loki/latest/query/), [TraceQL](https://grafana.com/docs/tempo/latest/traceql/), and dashboard datasets with [AdamW](https://arxiv.org/abs/1711.05101) weight decay. A higher-rank checkpoint (`r=128`, ~200 MB) overfit at default scale (`0.50`); lowering the LoRA inference scale to `0.20` recovered accuracy without retraining.
- LoRA merging (`fadapt_tool.py merge`): supports exact rank concatenation, thin-QR [SVD](https://en.wikipedia.org/wiki/Singular_value_decomposition), [TIES-Merging](https://arxiv.org/abs/2306.01708), norm-matched rescaling, and collinear [WiSE-FT](https://arxiv.org/abs/2109.01903)/[WARP](https://arxiv.org/abs/2406.10200) interpolation (`>99.99%` [Frobenius energy](https://en.wikipedia.org/wiki/Matrix_norm#Frobenius_norm) at `r=32`). Merged checkpoints did not exceed the best single checkpoint.
- On-policy [RFT](https://arxiv.org/abs/2308.01825) + [DPO](https://arxiv.org/abs/2305.18290) (`v6`–`v9`): uses a 400-task procedural mock-MCP simulator covering `$__range` dashboards, truncated-log LogQL queries, [OpenTelemetry (OTLP)](https://opentelemetry.io/docs/specs/otlp/) nanosecond traces, PromQL, and multi-signal [RCA](https://en.wikipedia.org/wiki/Root_cause_analysis). Training on Apache-2.0 `Inkling-2-Mini` rollouts up to `max_seq=4096` gained `+10.0` score points at `k=3` over SFT `v3`.
- Dense 8B baseline (`Qwen3-8B-4bit`): `serve_mlx.py` uses exact KV prefix caching (`92.6–92.9%` token cache hit rate). Zero-shot (`4.62 GB`) and LoRA fine-tuned (`4.84 GB`) dense 4-bit `Qwen3-8B` scored `18.8%` `Pass@1` and `20.3%` overall score with `8–13` timeouts.

## Benchmark Reports

- [reports/o11y_bench_v1_1_k3_comparison.md](reports/o11y_bench_v1_1_k3_comparison.md): Multi-trial `k=3` results (`O11y-1 Flash`, `v3`, `v7`, `v8`, `v9`) and per-task reliability matrix.
- [reports/o11y_bench_v1_1_comparison.md](reports/o11y_bench_v1_1_comparison.md): Live Docker `k=1` results across all waves and the `Qwen3-8B-4bit` comparison.
- [reports/o11y_bench_v1_1_investigations_all11.md](reports/o11y_bench_v1_1_investigations_all11.md): All 11/11 live incident investigation tasks.
- [reports/comparison.md](reports/comparison.md): 24-task offline deterministic suite (Waves 1–16).
- [reports/perf_analysis.md](reports/perf_analysis.md): KV-cache hit rate and proxy latency profiling.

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

# Serve Neutrino-2 with the v9 RL adapter (4.89 GB total)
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

- Original code and documentation in this repository are licensed under Apache-2.0.
- Neutrino-2 weights, runtime, and format are owned by Fermion Research and governed by the Fermion Community License 1.1 (weights are stored externally at `~/.fermion/models/` and are not committed).
- Fermion Community License 1.1 §4.1: zero Neutrino-2 outputs were used to train or distill any model or adapter; all rollouts used Apache-2.0 `Inkling-2-Mini`.
- Anti-leakage: automated filters enforce zero overlap with eval services, metrics, UIDs, trace IDs, alerts, timestamps, and `grafana/o11y-bench` task specs.
