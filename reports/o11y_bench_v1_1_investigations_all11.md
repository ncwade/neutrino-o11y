# Live Docker `grafana/o11y-bench` v1.1 — ALL 11/11 `investigation` Tasks (Before/After `.fadapt` Ablation)

Apples-to-apples comparison across every `investigation` (multi-signal RCA) task in `grafana/o11y-bench` v1.1 (`k=1` local, `k=3` / 33 trials for cloud `O11y-1 Flash`).

## Summary Table (11/11 Tasks)

| System | Footprint | Trials | Pass@1 | Mean Reward | Det Checks Only |
| --- | ---: | ---: | ---: | ---: | ---: |
| **O11y-1 Flash** *(official Claude Haiku 5.5)* | Cloud | 33 | 90.9% (30/33) *(Pass^3: 90.9%)* | 0.9820 | — |
| **O11y-1 Flash** *(local judge)* | Cloud | 33 | 100.0% (33/33) *(Pass^3: 100.0%)* | 1.0000 | 100.0% (33/33) |
| **Neutrino-2 + v3-fadapt s=0.50 + KV-Safe RAG** | **4.84 GB + 49.98 MB** | 11 | **45.5% (5/11)** | **0.6864** | 0.0% (0/11) |
| **Neutrino-2 + KV-Safe RAG** *(no adapter)* | **4.84 GB** | 11 | 36.4% (4/11) | 0.6823 | **18.2% (2/11)** |

## Per-Task Breakdown (All 11 `investigation` Tasks)

| Task | O11y-1 Flash *(Off.)* | O11y-1 Flash *(Loc.)* | RAG-only *(4.84 GB)* | v3+RAG *(4.89 GB)* | Δ (v3 − RAG) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cache-incident-blast-radius` | 3/3 (1.000) | 3/3 (1.000) | PASS (1.000) | PASS (1.000) | +0.000 |
| `cache-refresh-lag-handoff` | 3/3 (1.000) | 3/3 (1.000) | FAIL (0.650) | PASS (1.000) | +0.350 |
| `cache-rollout-trigger-check` | 3/3 (1.000) | 3/3 (1.000) | FAIL (0.294) | FAIL (0.647) | +0.353 |
| `dependency-outage-false-lead` | 3/3 (1.000) | 3/3 (1.000) | PASS (1.000) | PASS (1.000) | +0.000 |
| `deployment-blast-radius-check` | 3/3 (1.000) | 3/3 (1.000) | FAIL (0.167) | PASS (1.000) | +0.833 |
| `incident-triage` | 0/3 (0.802) | 3/3 (1.000) | PASS (1.000) | FAIL (0.714) | -0.286 |
| `payment-error-blast-radius` | 3/3 (1.000) | 3/3 (1.000) | PASS (1.000) | FAIL (0.389) | -0.611 |
| `payments-path-root-cause` | 3/3 (1.000) | 3/3 (1.000) | FAIL (0.722) | FAIL (0.500) | -0.222 |
| `retry-backlog-incident` | 3/3 (1.000) | 3/3 (1.000) | FAIL (0.450) | FAIL (0.300) | -0.150 |
| `service-degradation-rca` | 3/3 (1.000) | 3/3 (1.000) | FAIL (0.500) | PASS (1.000) | +0.500 |
| `slow-path-hotspot-correlation` | 3/3 (1.000) | 3/3 (1.000) | FAIL (0.722) | FAIL (0.000) | -0.722 |

## Key Takeaways

- **Adding `v3-fadapt s=0.50` (+49.98 MB) lifted full 11/11 `investigation` Pass@1 by `+9.1 pp` (`36.4% → 45.5%`, `4/11 → 5/11`)** and edged Mean Reward up (`0.6823 → 0.6864`).
- **Per-task deltas (`v3+RAG` vs. `RAG-only`)**: improved **4** (`cache-refresh-lag-handoff`, `cache-rollout-trigger-check`, `deployment-blast-radius-check`, `service-degradation-rca`), tied **2**, regressed **5** (`incident-triage`, `payment-error-blast-radius`, `payments-path-root-cause`, `retry-backlog-incident`, `slow-path-hotspot-correlation`).
- **Calibration note**: On these 11 `investigation` tasks, official Claude Haiku 5.5 scored `90.9%` Pass@1 (`0.9820`) vs. local judge `100.0%` (`1.0000`).
- **Full Harbor traces** preserved under gitignored `data/o11y-bench/jobs/{neutrino2-v3-s050-rag-inv11,neutrino2-rag-inv11}` for optional `--offline` Claude Haiku regrade anytime.
