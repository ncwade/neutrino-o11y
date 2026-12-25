# Wave 5 Performance Analysis: `Neutrino-2` on Live `o11y-bench` v1.1

> **Scope & methodology:** Read-only, CPU-only profiling over Wave 5 artifacts captured on **Apple M3 Pro (11 cores, 36 GiB unified memory)** running `fermion serve neutrino-2 --ctx 64k --kv auto` (`Fermion-KV (Balanced)` / `k4v2`, `523.3 MB` KV, `5.70 GB` resident) behind `neutrino_o11y.gateway.proxy`.
> Sources:
> - `reports/w5_stage_a_rag.server.log` (197 `200 OK` + 2 disconnected `180s` turns + 1 trailing unfinished prefill)
> - `reports/w5_stage_a_rag.proxy.log` (195 `200`, 1 `400`, 1 `502`)
> - `reports/w5_kv_smoke2.server.log` / `reports/w5_kv_smoke2.proxy.log` (`--n-concurrent 2` disconnect trace)
> - `data/o11y-bench/jobs/neutrino2-kv-rag-k3/` (**13 completed trials** + 1 partial 14th trial; **176 agent steps** matched 1:1 to server log wall times)
> - `data/o11y_bench_ref/o11y-1-flash-high-k3/` (all **192 reference trials / 64 tasks** for tool-usage census)
> - `.venv/lib/python3.14/site-packages/fermion/_neutrino2/{engine,runtime,server,profiles}.py` & `fermion/cli.py`

---

## Executive Summary

Measured baseline wall time is **`361.22s/trial` (6.02 min/trial)** — **1.81h** for 18 tasks, **6.42h** for 64 tasks (`k=1`), **19.27h** for 192 trials (`k=3`).

Two non-model bugs account for **~80% of all prefilled tokens** and **the majority of `600s` timeouts**:

1. **100.0% (56/56) of all intra-task KV-cache resets back to position `25,586` are caused by `gateway/rag.py` mutating `step[i-2]`'s tool message ephemerally** (and **50.0% [28/56]** of those triggers are **false positives**, because `knowledge_base.py` lists bare `"loki"`, `"tempo"`, and `"promql"` inside `error_patterns`). This single bug wastes **`238,094` re-prefilled tokens (`53.8%` of all prefilled tokens, `~25.4 min` in just 14 trials)** and directly triggered the two `180s` disconnected retries (`360.7s`) that killed `dashboard-add-cache-lag-panels`.
2. **`query_prometheus` range arrays alone are `74.7%` of tool output bytes (`231,814` chars) and `~135.6K` tokens (`~64%` of all genuine new context!)**, because JSON numeric arrays (`[1798206481.393,"0"]`) tokenize at **`1.71 chars/token`** (2.3x worse than naive `4 chars/tok`). Summarizing range arrays >20 points cuts `query_prometheus` bytes by **`85.7%` (`231,814` → `33,260` chars)** and drops the worst single tool response from **`35,269` chars (`21,737` tokens, `148.1s` prefill)** to ~`400` tokens (~`2.6s` prefill).

Combined with overlapping Docker lifecycle (`61.8s/trial`, `17.1%`) via an `asyncio.Semaphore(1)` queue in `gateway/proxy.py` at `--n-concurrent 2`, average trial wall time drops from **`361.2s` → `~70–95s` (`~3.8–5.1x` end-to-end speedup)** with **zero accuracy loss** (and likely *higher* accuracy by eliminating spurious recovery hints and `600s` timeouts).

---

## 1. End-to-End Measured Time & Token Breakdown

### 1.1 Per-Trial Phase Breakdown (`n = 13` completed trials)

| Phase | Mean (s) | Sum (s) | % of Total | Min–Max (s) | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `environment_setup` | `2.59` | `33.7` | `0.7%` | `2.5–3.0` | Harbor container creation |
| `agent_setup` | `0.22` | `2.8` | `0.1%` | `0.2–0.2` | Copy `system_prompt.txt` |
| `agent_init_wait` | `38.42` | `499.4` | `10.6%` | `14.2–75.3` | Docker `o11y-stack` boot + telemetry ingest + `mcp-grafana` ready (before ATIF `step 1`) |
| `agent_loop` | `292.77` | `3,806.1` | `81.1%` | `24.3–584.2` | LLM prefill + decode + MCP tool exec + hanging timeouts |
| `agent → verifier` gap | `0.68` | `8.9` | `0.2%` | — | Artifact collection |
| `verifier` | `5.73` | `74.5` | `1.6%` | `1.6–16.3` | Deterministic stack checks + `truth.json` |
| `teardown` | `20.80` | `270.4` | `5.8%` | `20.7–20.9` | Docker stop/rm (`verifier.finished_at → trial.finished_at`) |
| **Total trial** | **`361.22`** | **`4,695.9`** | **`100.0%`** | **`93.7–628.7`** | **Docker lifecycle (`env + boot + tdwn`) = `61.81s` (`17.1%`)** |

**Timeout impact:** **`3 / 13` trials (`23.1%`)** hit the `600s` `AgentTimeoutError` (`cache-refresh-lag-handoff`, `dashboard-add-cache-lag-panels`, `dashboard-create-service-overvie`), consuming **`1,882.9s` (`40.1%` of total wall time)**. The 10 non-timeout trials averaged **`281.3s`** total (`250.5s` `agent_execution`).

### 1.2 Inside `agent_loop`: LLM Prefill vs. Decode vs. MCP Execution

Matched **176 / 176** trajectory agent steps (14 trials incl. partial 14th) directly to `w5_stage_a_rag.server.log` timestamps:

- **MCP tool execution + proxy + JSON overhead:** **`9.0s` total across 176 steps (`0.051s` mean, `0.018s` median, `0.497s` max — `0.2%` of trial time)**. Every `0.37–0.38s` spike occurs strictly on `step 3` (first HTTP connect per trial).
- **Server log LLM wall time (`197` `200 OK` turns = `4,100.7s`):**
  - **Prefill:** **`3,278.3s` (`79.9%`)** — `513,615` new tokens @ **`156.7 tok/s`** (`6.38 ms/tok`). Linear fit: `t_prefill_s = -0.066 + 0.006408 * new_tokens` (`156.1 tok/s` marginal).
  - **Decode:** **`822.5s` (`20.1%`)** — `32,229` output tokens @ **`39.2 tok/s`** (`25.52 ms/tok`).
- **Disconnected `180s` retries (`2` turns):** **`360.7s`** (`dashboard-add-cache-lag-panels` hit `proxy.py`'s `180.0s` timeout twice on `54,146 in [28,078 cached] → 26,068 new tokens` at `180.52s` and `180.20s`).
- **Cold vs. Warm Prefix Prefill (`w5_neutrino2_kv_rag_k3.server.log` vs. `w5_stage_a_rag.server.log`):**
  - Cold `25,586`-token prefix (tools + system): **`~130–150s`** once per server boot; `.fkvsnap` (`298.1 MB`) preload: **`196.9 ms`** (`0.2s`).
  - Warm cached turn (`<100` new tokens): **`1.6–3.2s`**.

| Context (`in_tok`) | Turns | Mean Decode (`tok/s`) | Mean Prefill (`tok/s`) | Mean New Tok | Mean Out Tok | Mean Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `25K–28K` | 78 | `42.7` | `151.7` | `923.7` | `97.0` | `8.43s` |
| `28K–32K` | 58 | `43.3` | `166.8` | `2,372.2` | `147.0` | `17.74s` |
| `32K–40K` | 30 | `41.0` | `162.9` | `3,378.8` | `295.9` | `28.31s` |
| `40K–65K` | 31 | `36.5` | `149.4` | `6,536.1` | `234.3` | `50.47s` |

Prefill rate by `new_tok` chunk size (note `FV51_PREFILL_CHUNK=512` overhead below 100 tokens):

| `new_tok` Bucket | Turns | Mean New | Mean Prefill (s) | Rate (`tok/s`) | `ms/tok` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `1–99` | 27 | `46.5` | `0.53s` | `87.3` | `11.46` |
| `100–499` | 47 | `301.6` | `2.10s` | `143.4` | `6.97` |
| `500–1,499` | 42 | `924.5` | `6.63s` | `139.4` | `7.18` |
| `1,500–3,499` | 37 | `2,206.8` | `13.36s` | `165.2` | `6.05` |
| `3,500–10,000` | 34 | `6,145.0` | `38.25s` | `160.7` | `6.22` |

### 1.3 Exact Root Cause of Intra-Task KV Cache Thrashing (`58.3%` Wasted Prefill)

Across all `162` intra-task turn transitions in the 14 trajectories (`442,925` new prefilled tokens):

| Transition Type | Count | `step[i-2]` Triggered `detect_trailing_tool_error` | Redundant Re-Prefilled Tokens | % of All New Prefill | Est. Time (@ `6.41 ms/tok`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean contiguous HIT (`cached == prev_end`) | `96` | **`0 / 96` (`0.0%`)** | `0` | `0.0%` | `0.0s` |
| Full RESET to `25,586` (`snap_sys`) | `56` | **`56 / 56` (`100.0%`)** | **`238,094`** | **`53.8%`** | **`1,526.2s` (`25.4 min`)** |
| Partial rewind (e.g. `strip_think` / `snap_turn`) | `10` | `2 / 10` (`20.0%`) | `20,055` | `4.5%` | `128.6s` (`2.1 min`) |
| **Total wasted intra-task re-prefill** | **`66`** | — | **`258,149`** | **`58.3%`** | **`1,654.7s` (`27.6 min`)** |
| Genuine minimum new tokens | — | — | `184,776` | `41.7%` | `1,184.4s` (`19.7 min`) |

**Unexplained resets: `0 / 56`.** Mechanism:
1. On turn `i-1`, `gateway/rag.py:inject_rag_context` appends `[O11y Recovery Hint]` to the trailing `tool` message (`step[i-2]`).
2. On turn `i`, Harbor sends the **unmodified** original history (without the proxy's ephemeral hint on `step[i-2]`).
3. `fermion/_neutrino2/runtime.py:1355-1460` matches **exact whole-snapshot prefixes** only (`live`, `snap_turn` slot 1, `snap_sys` slot 0, `_conv_snaps` slots 2–3) — it has **no arbitrary-position KV rollback**. Mutating `step[i-2]` breaks `live`, `snap_turn`, and `_conv_snaps` simultaneously, forcing fallback all the way to `snap_sys` (`25,586`).
4. **Breakdown of the 56 triggers:**
   - **`28 / 56` (`50.0%`) false-positive keyword matches** — `src/neutrino_o11y/gateway/knowledge_base.py:334,365,380` include bare **`"promql"`**, **`"loki"`**, **`"tempo"`**, and **`"pipeline"`** in `error_patterns`! Returning `list_datasources` (contains `"tempo"`) or `get_dashboard_by_uid` (contains `"loki"`) injects a bogus recovery hint, inflates a `2–4` char empty response to `168–290` tokens, confuses the model (literally observed: `"The hint is odd but not an error"`), and busts the KV cache on the next turn.
   - **`12 / 56` (`21.4%`) bare empty results** (`[]` / `{}` on valid discovery queries).
   - **`16 / 56` (`28.6%`) real errors** (all `query_loki_logs` parse errors).

### 1.4 Output Token Composition (`<think>` Reasoning vs. Tool Calls vs. Visible Answer)

Across 14 trajectories (`176` agent steps, `30,247` completion tokens incl. hidden `<think>`, avg `171.9 tok/step`):
- **Steps with `reasoning_content`:** `110 / 176` (`62.5%`).
- **Serialized char share (`85,807` total chars):**
  - `tool_calls` JSON: `46,942` chars (**`54.7%`**)
  - `reasoning_content` (`<think>`): `26,989` chars (**`31.5%`**, ~`6,747` tok, avg **`~38.3 tok/step`** — roughly **`~22–25%` of total completion tokens**)
  - Visible `message`: `11,876` chars (**`13.8%`**, ~`2,969` tok)
- **Step split:** `166` tool-call steps averaged **`157.8` out tok** (`max 2,948`), `10` final-answer steps averaged **`404.8` out tok** (`max 644`).

> **Key insight:** Because decode is only `20.1%` of LLM wall time and hidden `<think>` is only ~`22–25%` of decode tokens at `--effort medium`, disabling thinking (`--effort none`) saves only **`~4–5%` of LLM wall time** — far less than fixing KV thrashing (`~54%` of prefill) or compacting `query_prometheus` (`~64%` of real new tokens).

---

## 2. `fermion-research` Runtime Knobs Audit

| Knob / Setting | Source Location | Current Value / Behavior | Speedup / Memory Impact | Accuracy Impact & Recommendation |
| --- | --- | --- | --- | --- |
| `FV51_PREFILL_CHUNK` | `engine.py:129` | `os.environ.setdefault("FV51_PREFILL_CHUNK", "512")` | Default `512` already gives `20–38%` speedup on `150–380`-token turns vs `128`. Larger (`1024`/`2048`) only helps giant `>512`-tok prefills (marginal on M3 Pro since `1,500–3,499` already plateaus at `165.2 tok/s` vs `139.4` at `500–1,499`). | **Zero** (numerically equivalent). Worth a 1-command A/B (`FV51_PREFILL_CHUNK=1024`) only after fixing #1 and #2. |
| `fv51_set_turbo_mode(enabled, exit_thresh=0.5)` | `engine.py:333,972` | Bound in ctypes (`lib`), **NOT exposed** in `fermion/cli.py` or `server.py`. | Layer early-exit acceleration (decode-focused). Programmatic-only; cannot be toggled via `fermion serve`. | **Slight–moderate risk** (threshold-dependent early exit on MoE tool-call JSON). Not recommended as a first lever while decode is only `20.1%` of time. |
| `--kv-blk-skip` / `fv51_set_kv_blk_skip` | `cli.py:1479`, `engine.py:232,440`, `server.py:1450` | Exposed on CLI & HTTP API; default `False`. Help text: *"enable block-skip acceleration for 131K context"*. | Negligible at `25–50K` ctx (tuned for 131K sparse KV attention). | **Potential slight tradeoff** on exact needle retrieval in long `query_prometheus`/log outputs. Leave **off** at `64K`. |
| `--effort none\|low\|medium\|high\|xhigh` | `cli.py:1486`, `runtime.py:46-81`, `server.py:1523` | Default **`medium`** (`0.45`, thinking budget `min(4096, max(1024, max_tokens-2048))`). `low`=`min(2048, ...)`; `none`=`0`. | Saves **`~22–25%` of decode tokens** (`~38 tok/step` avg) → **`~4–5%` of LLM wall time** (`~1.05x`). Note `runtime.py:1495`: with `effort none` + tools, it masks `<think>` only right after a tool result so the model still calls tools reliably. | **Zero–slight** for `low`; **slight–moderate** for `none` on multi-step `investigation` / `dashboarding` tasks. Keep `medium` or test `low` after #1/#2. |
| `--kv compact` (`k3v2`) vs `balanced`/`auto` (`k4v2`) | `profiles.py:22-38,513` | `auto` selects `k4v2` (`83.3 + 0.006714 MiB/tok` = **`523.3 MB`** at 64K). `compact` selects `k3v2` (`83.0 + 0.005574 MiB/tok` = **`448.3 MB`** at 64K). | **`-75.0 MB` (`-14.3%`) KV RAM** at 64K ctx. Negligible prefill gain (expert-bandwidth/compute bound on M3 Pro). | **Slight** (3-bit keys vs 4-bit keys). Keep `auto` (`k4v2`) on 36 GiB M3 Pro — memory is not the bottleneck (`5.70 GB` res). |
| `FERMION_CONV_CACHE_SLOTS` | `runtime.py:686-691` | Default **`"2,3"`** (2 full-global conversation snapshots in RAM, LRU). | Keeps 2 concurrent conversations from evicting each other's KV cache on Apple Silicon, **up to budget**. | **Zero**. Useful when paired with `proxy.py` semaphore queuing (`--n-concurrent 2`). |
| `FERMION_CONV_CACHE_MAX_TOKENS` | `runtime.py:691` | Default **`49152`**. | **Real bug seen at turn 90!** Once `dashboard-add-cache-lag-panels` passed `49,152` (`50,426` tokens), `_save_conv_snapshot()` stopped saving (`runtime.py:1187`), contributing to the fallback to `28,078` and the `180s` disconnect. Raise to **`65536`** if contexts still exceed `49K` (though Fix #2 keeps them `<35K`). | **Zero** (uses ~`350–450 MB` extra unified memory on 36 GiB Mac). |
| `_generation_lock()` / Request queuing | `runtime.py:1004-1020,1344` | Apple Silicon runs **1 generation at a time** (`threading.Lock`, `FERMION_REQUEST_WAIT_S=600s`; HTTP `503` only on timeout). | **Why `--n-concurrent 2` failed in `w5_kv_smoke2`:** Request 1 held `_generation_lock()` for **`130.92s`**. Request 2 queued inside `fermion` while `proxy.py`'s **`180.0s`** `httpx` timeout clock was already ticking, then ran `~126s` of cold prefill → `proxy.py` timed out and returned **`502 Bad Gateway`**, causing `client disconnected; stopped after 16 tokens · 256.94s`. | **Zero**. Fix cleanly with `asyncio.Semaphore(1)` + higher `timeout_seconds` inside `proxy.py` (see Rank #3 below). |

---

## 3. Prompt, Tool-Schema & Tool-Response Bloat Audit

### 3.1 Static Prefix (`25,586` tokens)

- `data/o11y-bench/agents/system_prompt.txt` is only **`596` bytes (`~150` tokens, `0.6%`)**.
- The remaining **`~25,436` tokens (`99.4%`)** are the **60 `mcp-grafana` v2.0.2 tool JSON schemas** (`entrypoint.sh:185` already passes `--disable-sift --disable-oncall --disable-incident --disable-asserts --disable-pyroscope` where supported).
- **Exact per-tool schema JSON bytes are NOT saved in `trajectory.json`**, so we do not invent per-tool byte numbers. Instead, we measured the **actual tool usage census across ALL 192 official `O11y-1 Flash` trials (all 64 tasks)**:
  - **Only `38 / 60` tools were ever called** across 192 trials (`~22` tools = `~37%` of the tool surface had **0 calls** across the entire benchmark!).
  - **Top 15 tools cover `94.7%` of all `2,916` calls** (`query_loki_logs`: 954, `query_prometheus`: 631, `query_tempo_metrics`: 307, `search_tempo_traces`: 234, `get_tempo_trace`: 208, `list_datasources`: 205, `list_prometheus_metric_names`: 145, `list_prometheus_label_values`: 128, `list_loki_label_values`: 124, `list_loki_label_names`: 95, `get_dashboard_property`: 78, `list_prometheus_label_names`: 72, `get_tempo_traceql_docs`: 70, `list_tempo_attribute_names`: 67, `list_tempo_attribute_values`: 29).
  - **Rarely-used/zero-use categories** (`snapshot`, `folder`, `navigation`, `rendering`, `config`, `provisioning`, `sql`, `plugin`, `runpanelquery`, `examples`): disabling unused categories via `mcp-grafana --disable-*` or allowlisting in `proxy.py` removes **~`22` unused tools** → estimated **`~8,000–9,500` tokens removed** (`25,586` → **`~16,000–17,500` tokens**, `-31–37%` cold prefix) if filtered proportionally to tool count; combining with schema description compaction (~25–35% shorter `description` strings) could push it toward **`~11,000–13,000` tokens**.
  - **Crucial caveat on wall-clock value:** Because `.fkvsnap` already caches the `25,586`-token prefix across **every** task and trial (only `196.9 ms` reload), pruning `25.6K → 16K` saves **`~60s` once per server boot** (NOT per trial!), plus modest quadratic-attention reduction at `30–50K` ctx (`~10–15%` faster decode, `~65 MB` less KV RAM) and more headroom below `FERMION_CONV_CACHE_MAX_TOKENS=49152`.

### 3.2 Dynamic Tool Responses (`310,253` chars across 14 trials)

**Measured `chars/token` ratios on single-tool clean KV hits** (much denser than prose `4 chars/tok` because JSON numeric arrays fragment into digit tokens):

| Tool | Calls | Total Chars | Avg Chars | Max Chars | % of Tool Bytes | Measured `ch/tok` | Est. Total Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `query_prometheus` | 40 | `231,814` | `5,795` | `35,269` | **`74.7%`** | **`1.71`** | **`~135,564`** |
| `query_loki_logs` | 49 | `55,533` | `1,133` | `4,361` | **`17.9%`** | **`1.88`** | **`~29,539`** |
| `get_dashboard_by_uid` | 8 | `11,262` | `1,408` | `1,949` | `3.6%` | `1.49`* | `~5,631` |
| `list_datasources` | 20 | `2,318` | `116` | `128` | `0.7%` | `0.45`* | `~1,159` |
| `query_prometheus_histogram` | 2 | `2,274` | `1,137` | `1,746` | `0.7%` | `1.63` | `~1,393` |
| `search_docs` | 1 | `1,356` | `1,356` | `1,356` | `0.4%` | `3.21` | `~423` |
| All other 16 tools | 54 | `5,696` | `105` | `432` | `1.8%` | — | `~2,848` |
| **Total** | **174** | **`310,253`** | **`1,783`** | **`35,269`** | **`100.0%`** | — | **`~176,557`** |

*\*Note: `get_dashboard_by_uid` and `list_datasources` single-tool hit ratios are artificially low because false-positive `[O11y Recovery Hint]` blocks (~`160–195` tokens) were appended inside those turns.*

- **Pure JSON whitespace compaction saves `0.0%` (`95` chars total!)** — `mcp-grafana` already emits minified JSON.
- **`query_prometheus` range-array summarization saves `85.7%` of bytes (`231,814` → `33,260` chars, measured directly across all 14 trajectories!)**: e.g., `service_cache_refresh_lag_seconds` over `now-6h` at `stepSeconds=60` emits 360+ `[1798206481.393,"0"]` tuples (`35,269` chars = **`21,737` tokens**, **`148.11s` prefill**). Replacing `values` arrays of length `>20` with `{metric, n, start, end, min, max, avg, nonzero_n, sample[<=12]}` reduces those tokens by **`~85%` (`~116K` tokens saved across 14 trials ≈ `~745s` = `53s/trial`!)**.
- **Critical KV-cache caveat:** Compaction MUST either run **client/MCP-side** (so Harbor stores the compacted JSON in history) **or** be applied **deterministically and idempotently to ALL `role == "tool"` messages `0..N` on every request** in `proxy.py` — otherwise mutating only the trailing tool message will cause the exact same KV-cache bust as Fix #1!

---

## 4. Concurrency & `tycho` Offload Analysis

### 4.1 `--n-concurrent 2..4` with `asyncio.Semaphore(1)` in `gateway/proxy.py`

- **Measured Docker lifecycle per trial (`n = 13`):** `env_setup (2.59s) + agent_init_wait (38.42s) + teardown (20.80s)` = **`61.81s/trial` (`17.1%` at baseline)**.
- **After Fixes #1 & #2** drop average LLM time per trial from `~293s` to **`~75–95s`**, Docker lifecycle becomes **`~39–45%` of sequential wall time**!
- With **`--n-concurrent 2` + `asyncio.Semaphore(1)` + `timeout_seconds=600.0`** in `gateway/proxy.py`:
  - Worker B's `61.8s` Docker boot/ingest/teardown runs **completely overlapped** with Worker A's serialized Metal GPU turns.
  - Because `fermion`'s `FERMION_CONV_CACHE_SLOTS="2,3"` holds 2 full-global KV snapshots in RAM (only `~300–450 MB` each on 36 GiB M3 Pro — total `<2 GB`!), switching between Worker A and Worker B costs `<5 ms` (`snapshot_restore`) instead of `130s` cold prefill!
  - **Time saved:** **`~55–60s/trial`** (~**`1.18x` standalone**, **`~1.45–1.65x` on top of Fixes #1 & #2**), with **zero `502` disconnects** (note: raise `proxy.py`'s `timeout_seconds` from `180.0` to `600.0` so queued requests never hit `httpx.ReadTimeout` while waiting for the semaphore!).

### 4.2 Hardware Offload: `tycho` (NixOS x86_64, 32-thread AMD Strix Halo, 62 GiB RAM, no NVIDIA GPU)

| Metric | Local (M3 Pro, 11-core, 36 GiB) | Offload Docker to `tycho` (SSH/remote Harbor) |
| --- | --- | --- |
| Docker boot + teardown share (current baseline) | `61.81s / 361.22s = 17.1%` | At best trims `agent_init_wait` (`38.4s` → ~`18–22s`, saves ~`16–20s/trial` = **`4–5%`**!) |
| Docker boot + teardown share (after Fixes #1 & #2) | `61.81s / ~145s = 42.6%`, **hidden to ~`0–10s` locally via `--n-concurrent 2` semaphore!** | Adds network RTT to every MCP/LLM call + image sync (`amd64` rebuild of `o11y-stack`!) + remote artifact retrieval + NixOS SSH tunnel fragility |
| GPU inference (`fermion serve`) | **Apple Silicon Metal 4 native (`156.7 tok/s` prefill, `39.2 tok/s` decode)** | **No NVIDIA GPU** → cannot run `fermion` CUDA or Metal kernels |

**Verdict: Keep everything local on M3 Pro.** Offloading Docker to `tycho` would require rebuilding the `amd64` `o11y-stack` image and maintaining cross-host Harbor tunnels for at most **~`4–5%` current wall-clock savings** (and essentially **`0%` net gain** once local `--n-concurrent 2` + `asyncio.Semaphore(1)` overlaps Docker boot with GPU turns). `tycho` is only worth using later for *pure CPU* jobs (training data prep, offline grading, or CPU-only tests).

---

## 5. Ranked Top 5 Concrete Speedups

| Rank | Optimization | Target Measured Waste | Est. Trial Time (vs. `361.2s`) | Speedup Multiplier | Accuracy Impact |
| ---: | --- | --- | ---: | ---: | --- |
| **#1** | **Fix `gateway/rag.py` KV-cache thrashing** (re-apply recovery hint idempotently to ALL error tool msgs `0..N` + remove bare `"loki"`/`"tempo"`/`"promql"`/`"pipeline"` from `knowledge_base.py:error_patterns`) | `238,094` wasted reset tok (`53.8%` of prefill) + `360.7s` disconnected retries | `361.2s → ~210–230s` | **`1.6–1.7x`** *(~`2.2x` on affected tasks)* | **Zero (likely positive!)** — removes bogus hints that confused model |
| **#2** | **Deterministic `query_prometheus` range-array summarization** (`values` >20 pts → `{n, start, end, min, max, avg, nonzero_n, sample[<=12]}` applied idempotently to all `tool` msgs `0..N`) | `231,814 → 33,260` chars (**`-85.7%`**), `~116K` tokens (`~64%` of genuine new ctx) + eliminates `>49K` ctx overflows | `~220s → ~135–155s` *(cum. with #1)* | **`~1.5x`** *(cum. **`~2.4x`**)* | **Zero–slight positive** (model sees exact min/max/avg/spikes instead of 360 zeros; keep `sample` of non-zero pts) |
| **#3** | **Proxy `asyncio.Semaphore(1)` queue + `timeout=600s` + `--n-concurrent 2` + `FERMION_CONV_CACHE_MAX_TOKENS=65536`** | Overlaps `61.8s` Docker lifecycle behind serialized Metal GPU turns; eliminates `502` & `>49K` snapshot drop | `~145s → ~80–95s` *(cum. with #1–2)* | **`~1.5–1.7x`** *(cum. **`~3.8–4.5x`**)* | **Zero** (byte-identical requests/KV caches) |
| **#4** | **Tune `--effort low` (or `none` on non-investigation tasks)** | Hidden `<think>` ≈ `~22–25%` of decode tokens (`~38 tok/step`); decode is `20.1%` of baseline LLM time (~`40%` post-#1/#2) | `~88s → ~78–82s` *(cum. with #1–3)* | **`~1.08–1.12x`** *(cum. **`~4.4–4.6x`**)* | **Slight tradeoff** on multi-step RCA/dashboarding — A/B `low` vs `medium` on stratified 18 |
| **#5** | **Prune unused `mcp-grafana` tools (`~22/60` never called in 192 `O11y-1 Flash` trials) + compact tool descriptions** | `25,586` static prefix → ~`13–17K` tok (cached after 1st boot, so mostly saves attention cost & `65–130 MB` KV RAM) | Cold boot `135s → ~75s`; warm `~80s → ~72–76s` | **`~1.05–1.10x` warm** *(**`1.8x` cold boot**)* | **Zero** if using exact 38-tool allowlist from `O11y-1 Flash` census |

> **Projected full Wave 5 wall-clock times (with #1 + #2 + #3, zero-accuracy-loss tier):**
> - **Stratified 18 tasks (`k=1`):** `1.81h` → **`~25–29 min`**
> - **Full 64 tasks (`k=1`):** `6.42h` → **`~1.4–1.6h`**
> - **Full 64 tasks (`k=3`, 192 trials):** `19.27h` → **`~4.3–4.8h`**

---

## 6. Exact Implementation Sketches

### Fix #1: `src/neutrino_o11y/gateway/knowledge_base.py` & `rag.py`

```diff
--- a/src/neutrino_o11y/gateway/knowledge_base.py
+++ b/src/neutrino_o11y/gateway/knowledge_base.py
@@ -334,1 +334,1 @@
-        error_patterns=("parse error", "bad_data", "invalid parameter", "unexpected", "unknown function", "expected type instant vector", "promql"),
+        error_patterns=("parse error", "bad_data", "invalid parameter", "unexpected", "unknown function", "expected type instant vector"),
@@ -365,1 +365,1 @@
-        error_patterns=("logql", "loki", "parse error", "pipeline", "empty stream", "no logs", "syntax error", "stream selector"),
+        error_patterns=("parse error", "empty stream", "syntax error", "bad_data"),
@@ -380,1 +380,1 @@
-        error_patterns=("traceql", "tempo", "no traces", "\"traces\": []", "\"traces\":[]", "invalid trace", "unknown intrinsic"),
+        error_patterns=("parse error", "invalid trace", "unknown intrinsic"),
```

And in `src/neutrino_o11y/gateway/rag.py`:
- Replace `detect_trailing_tool_error` with **deterministic per-message re-application across ALL `role == "tool"` messages `0..N`** (strictly triggered on real errors: `isError` / `"parse error"` / `"bad_data"` / `"syntax error"` / `"validation error"`, NOT bare `[]`/`{}` or `"no logs"` inside normal hints!).
- Result: `messages[0..k]` is **100.0% byte-identical across turns `k..N`**, turning `56/56` resets into `56/56` clean KV hits.

### Fix #2: Deterministic `query_prometheus` Range-Array Compactor (in `proxy.py`)

Apply **idempotently across ALL `role == "tool"` messages `0..N`** on every request (preserving KV prefix immutability!):

```python
def compact_prometheus_tool_content(content: str, *, max_points: int = 20, max_sample: int = 12) -> str:
    """Summarize range-query series > max_points deterministically (KV-cache-safe across turns)."""
    if '"values":[[' not in content:
        return content
    try:
        obj = json.loads(content)
        data = obj.get("data")
        if not isinstance(data, list):
            return content
        out = []
        changed = False
        for ser in data:
            vals = ser.get("values") if isinstance(ser, dict) else None
            if isinstance(vals, list) and len(vals) > max_points:
                nums = [float(v) for _, v in vals]
                nz = [[ts, v] for ts, v in vals if float(v) != 0.0]
                out.append({
                    "metric": ser.get("metric"),
                    "n": len(vals), "start": vals[0][0], "end": vals[-1][0],
                    "min": min(nums), "max": max(nums),
                    "avg": round(sum(nums) / len(nums), 6),
                    "nonzero_n": len(nz),
                    "sample": nz[:max_sample] if nz else vals[:3],
                })
                changed = True
            else:
                out.append(ser)
        return json.dumps({"data": out}, separators=(",", ":")) if changed else content
    except Exception:
        return content
```

### Fix #3: Serialized GPU Queue in `src/neutrino_o11y/gateway/proxy.py`

```diff
--- a/src/neutrino_o11y/gateway/proxy.py
+++ b/src/neutrino_o11y/gateway/proxy.py
@@ -42,1 +42,1 @@
-    timeout_seconds: float = 180.0
+    timeout_seconds: float = 600.0
@@ -107,0 +108,1 @@
+    app.state.upstream_sem = asyncio.Semaphore(1)
@@ -200,4 +202,5 @@
         try:
-            upstream_resp = await _client().post(upstream_url, json=body, headers=headers)
+            async with app.state.upstream_sem:
+                upstream_resp = await _client().post(upstream_url, json=body, headers=headers)
```

Launch with:
```bash
FERMION_CONV_CACHE_MAX_TOKENS=65536 FERMION_CONV_CACHE_SLOTS=2,3 \
  fermion serve neutrino-2 --host 127.0.0.1 --port 8000 --ctx 64k --kv auto
# Harbor with: --n-concurrent 2 (against proxy on :8080 with NEUTRINO_TIMEOUT=600)
```
*(Streaming path should acquire `app.state.upstream_sem` across the full `aiter_bytes()` generator lifetime too.)*

### Fix #5: Proxy-side Tool Allowlist (Optional)

In `proxy.py`, filter `body["tools"]` deterministically (before forwarding, leaving tool ordering identical across all tasks) to the **38 tools used across all 192 `O11y-1 Flash` trials** (listed in Section 3.1) — or pass `--disable-<category>` flags in `o11y-bench/docker/entrypoint.sh` for unused categories (`snapshot`, `folder`, `rendering`, `navigation`, `sql`, `config`, `provisioning`). Always keep the allowlist static across all tasks so only **1** `.fkvsnap` is ever saved.
