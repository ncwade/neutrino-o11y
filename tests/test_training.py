"""Unit tests for the clean synthetic MLX training pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from neutrino_o11y.training.dataset_prep import (
    assert_clean_license,
    assert_no_eval_leakage,
    prepare_dataset,
)
from neutrino_o11y.training.mlx_lora import (
    build_fuse_command,
    build_lora_command,
    load_config,
    parse_mlx_log,
    run_experiment,
)
from neutrino_o11y.training.serve_mlx import create_app, parse_model_output
from neutrino_o11y.training.synth_data import (
    CATEGORIES,
    FORBIDDEN_EVAL_SERVICES,
    generate_dataset,
    validate_dashboard,
    validate_promql,
    write_jsonl,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "src" / "neutrino_o11y" / "training" / "configs"


def test_synth_data_schema_balance_and_validity(tmp_path: Path) -> None:
    records = generate_dataset(count=60, seed=123)
    assert len(records) == 60

    cats = {r["task_category"] for r in records}
    assert cats == set(CATEGORIES)

    required_keys = {"id", "source", "task_category", "tools", "messages", "passed", "metadata"}
    for rec in records:
        assert required_keys.issubset(rec.keys())
        assert rec["passed"] is True
        assert "neutrino" not in rec["source"].lower()
        assert len(rec["messages"]) >= 5

        # Validate every PromQL query and dashboard JSON inside tool calls
        for msg in rec["messages"]:
            for tc in msg.get("tool_calls") or []:
                fn = tc["function"]
                args = json.loads(fn["arguments"])
                if fn["name"] == "query_prometheus" and rec["task_category"] != "error_recovery":
                    assert validate_promql(args["expr"])
                if fn["name"] == "update_dashboard":
                    assert validate_dashboard(args["dashboard"])

    out_file = tmp_path / "trajectories.jsonl"
    stats = write_jsonl(records, out_file)
    assert stats["total_records"] == 60
    assert out_file.exists()


def test_synth_data_strictly_disjoint_from_eval_services() -> None:
    records = generate_dataset(count=120, seed=7)
    blob = json.dumps(records).lower()
    for svc in FORBIDDEN_EVAL_SERVICES:
        assert svc not in blob, f"Found forbidden eval service '{svc}' in synthetic data!"


def test_dataset_prep_splits_dedup_and_guards(tmp_path: Path) -> None:
    records = generate_dataset(count=36, seed=99)
    # Duplicate one record to verify dedup
    records.append(records[0])
    inp = tmp_path / "raw.jsonl"
    write_jsonl(records, inp)

    out_dir = tmp_path / "mlx_data"
    manifest = prepare_dataset(
        input_paths=[inp],
        output_dir=out_dir,
        tokenizer_name=None,
        mode="messages",
        seed=99,
    )
    assert manifest["filter_stats"]["read"] == 37
    assert manifest["filter_stats"]["deduped"] == 1
    assert manifest["filter_stats"]["kept"] == 36
    assert sum(manifest["trajectory_splits"].values()) == 36
    assert sum(manifest["splits"].values()) > 36  # Expanded per assistant turn
    for split in ("train.jsonl", "valid.jsonl", "test.jsonl"):
        p = out_dir / split
        assert p.exists()
        first = json.loads(p.read_text(encoding="utf-8").splitlines()[0])
        assert "messages" in first and "tools" in first
        assert first["messages"][-1]["role"] == "assistant"
        # Arguments should be normalized to dicts for HF Qwen3.5 templates
        for m in first["messages"]:
            for tc in m.get("tool_calls") or []:
                assert isinstance(tc["function"]["arguments"], dict)


def test_license_and_leakage_guards() -> None:
    bad_license = {
        "id": "x-1",
        "source": "neutrino-2-rag",
        "task_category": "promql_authoring",
        "messages": [],
        "metadata": {},
    }
    with pytest.raises(ValueError, match="LICENSE VIOLATION"):
        assert_clean_license(bad_license)

    bad_leak = {
        "id": "x-2",
        "source": "synthetic_clean",
        "task_category": "promql_authoring",
        "messages": [{"role": "user", "content": "Query errors for payments service"}],
        "metadata": {},
    }
    with pytest.raises(ValueError, match="Leakage detected"):
        assert_no_eval_leakage(bad_leak, FORBIDDEN_EVAL_SERVICES)


def test_mlx_configs_and_log_parser() -> None:
    for name in (
        "qwen3_0.6b_lora.yaml",
        "qwen3_1.7b_lora.yaml",
        "qwen3_4b_lora.yaml",
        "qwen35_0.8b_lora.yaml",
        "qwen35_2b_lora.yaml",
        "qwen35_4b_lora.yaml",
    ):
        cfg_path = CONFIG_DIR / name
        assert cfg_path.exists()
        cfg = load_config(cfg_path)
        assert cfg["lora_parameters"]["rank"] == 16
        assert cfg["grad_checkpoint"] is True
        assert cfg["mask_prompt"] is True
        assert "Qwen3" in cfg["model"]

    sample_log = """
Iter 1: Val loss 2.150, Val took 1.234s
Iter 15: Train loss 1.842, Learning Rate 1.200e-04, It/sec 1.12, Tokens/sec 850.1, Trained Tokens 1200, Peak mem 3.456 GB
Iter 50: Val loss 0.624, Val took 1.102s
Iter 50: Train loss 0.512, Learning Rate 8.000e-05, It/sec 1.15, Tokens/sec 870.3, Trained Tokens 4200, Peak mem 3.812 GB
Test loss 0.588, Test ppl 1.800.
"""
    parsed = parse_mlx_log(sample_log)
    assert parsed["initial_train_loss"] == pytest.approx(1.842)
    assert parsed["final_train_loss"] == pytest.approx(0.512)
    assert parsed["initial_val_loss"] == pytest.approx(2.150)
    assert parsed["final_val_loss"] == pytest.approx(0.624)
    assert parsed["test_loss"] == pytest.approx(0.588)
    assert parsed["peak_mem_gb"] == pytest.approx(3.812)

    rich_log = """
  iter   train_loss     tok/s     tokens
     1    val 1.850    4.12s
    15    0.942 ▼       620      12.4k
    50    val 0.412    4.05s
    50    0.318 ▼       645      41.2k
Test loss 0.391, Test ppl 1.478.
"""
    parsed_rich = parse_mlx_log(rich_log)
    assert parsed_rich["initial_train_loss"] == pytest.approx(0.942)
    assert parsed_rich["final_train_loss"] == pytest.approx(0.318)
    assert parsed_rich["initial_val_loss"] == pytest.approx(1.850)
    assert parsed_rich["final_val_loss"] == pytest.approx(0.412)
    assert parsed_rich["test_loss"] == pytest.approx(0.391)

    dry = run_experiment(
        config_path=CONFIG_DIR / "qwen3_0.6b_lora.yaml",
        fuse_output=Path("artifacts/models/test-fused"),
        dry_run=True,
    )
    assert dry["dry_run"] is True
    assert "lora_cmd" in dry and "fuse_cmd" in dry
    assert "fuse" in build_fuse_command("m", Path("a"), Path("b"))
    assert "lora" in build_lora_command(CONFIG_DIR / "qwen3_0.6b_lora.yaml")


def test_serve_mlx_tool_call_parsing_and_openai_endpoints() -> None:
    # 1. JSON <tool_call> format
    raw_json = '<think>need metrics</think>\n<tool_call>{"name":"query_prometheus","arguments":{"datasourceUid":"prom-main","expr":"up"}}</tool_call>'
    text, calls = parse_model_output(raw_json)
    assert text == ""
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "query_prometheus"
    assert json.loads(calls[0]["function"]["arguments"]) == {"datasourceUid": "prom-main", "expr": "up"}

    # 2. Qwen3.5 XML <function=...><parameter=...> format
    raw_xml = (
        "<tool_call>\n"
        "<function=search_traces>\n"
        "<parameter=datasourceUid>\ntempo-main\n</parameter>\n"
        "<parameter=query>\n{status=error}\n</parameter>\n"
        "<parameter=limit>\n10\n</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    text2, calls2 = parse_model_output(raw_xml)
    assert text2 == ""
    assert len(calls2) == 1
    assert calls2[0]["function"]["name"] == "search_traces"
    args2 = json.loads(calls2[0]["function"]["arguments"])
    assert args2 == {"datasourceUid": "tempo-main", "query": "{status=error}", "limit": 10}

    # 3. FastAPI endpoint contract test with fake backend
    class FakeBackend:
        model_id = "fake-qwen35"
        model_path = "fake-path"
        _model = object()
        _lock = None

        def generate_sync(self, messages, tools, max_tokens, temperature, top_p):
            return {
                "raw_output": raw_json,
                "prompt_tokens": 42,
                "completion_tokens": 18,
                "elapsed_seconds": 0.25,
            }

    client = TestClient(create_app(FakeBackend()))
    assert client.get("/health").status_code == 200
    assert client.get("/v1/models").json()["data"][0]["id"] == "fake-qwen35"
    resp = client.post(
        "/v1/chat/completions",
        json={"model": "fake-qwen35", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["choices"][0]["finish_reason"] == "tool_calls"
    assert body["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "query_prometheus"
    assert body["usage"]["total_tokens"] == 60


def test_inkling2_lora_helpers_and_fadapt_module_guard() -> None:
    pytest.importorskip("mlx_vlm")
    from neutrino_o11y.training.inkling2_lora import (
        FADAPT_COMPATIBLE_MODULES,
        _build_synthetic_model,
        attach_fadapt_lora,
    )

    assert {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"}.issubset(FADAPT_COMPATIBLE_MODULES)
    lm = _build_synthetic_model()
    with pytest.raises(ValueError, match="not FADAPT01-compatible"):
        attach_fadapt_lora(lm, target_modules=("unsupported_proj",))
    meta = attach_fadapt_lora(lm, layer_ids=[0, 1], target_modules=("q_proj", "o_proj"), rank=4, alpha=8.0)
    assert meta["attached_pairs"] == 4
    assert meta["trainable_tensors"] == 8
    assert meta["scale"] == pytest.approx(2.0)

    # Verify all 8 FADAPT01 modules (incl. r_proj, mlp_gate, mlp_resid) attach and emit canonical keys
    from neutrino_o11y.training.inkling2_lora import ALL_FADAPT_MODULES, run_synthetic_preflight
    pf = run_synthetic_preflight()
    assert pf["status"] == "ok"
    assert pf["nonzero_grad_tensors"] == pf["trainable_tensors"]
    assert pf["attached_pairs"] == len(ALL_FADAPT_MODULES) * 6


def test_real_world_data_contamination_and_cleaning_guards() -> None:
    from neutrino_o11y.training.real_world_data import (
        is_contaminated,
        strip_thinking_and_anchor,
    )

    raw = (
        "[DEVOPS TELEMETRY ANCHOR #12345]\nTask: Compare rate and irate.\n"
        "<Thinking>\nStep 1...\n</Thinking>\nUse rate() for alerts."
    )
    cleaned = strip_thinking_and_anchor(raw)
    assert "<Thinking>" not in cleaned
    assert "DEVOPS TELEMETRY ANCHOR" not in cleaned
    assert cleaned.endswith("Use rate() for alerts.")

    # Blocked source (rmems research-only) rejected
    assert is_contaminated(
        {"id": "x1", "source": "rmems/observability-debug-trajectories", "messages": []},
    ) == "blocked_source:rmems"

    # Local eval service rejected
    assert is_contaminated(
        {
            "id": "x2",
            "source": "erayack/PromQL-Repair-10K",
            "messages": [{"role": "user", "content": "Fix query for checkout service"}],
        }
    ) == "eval:checkout"

    # grafana/o11y-bench distinctive phrase rejected
    assert is_contaminated(
        {
            "id": "x3",
            "source": "erayack/PromQL-Repair-10K",
            "messages": [{"role": "user", "content": "Inspect cache refresh lag peak"}],
        },
        o11y_bench_phrases={"cache-refresh"},
    ) == "o11y_bench:cache-refresh"

    # Clean real-world example passes
    assert is_contaminated(
        {
            "id": "x4",
            "source": "erayack/PromQL-Repair-10K",
            "messages": [{"role": "user", "content": "Fix query for nginx_ingress_requests"}],
        },
        o11y_bench_phrases={"cache-refresh"},
    ) is None

    # Fermion §4.1 license block enforced
    with pytest.raises(ValueError, match="LICENSE VIOLATION"):
        is_contaminated({"id": "x5", "source": "neutrino-2", "messages": []})

    # LogQL / TraceQL prompt descriptor helpers
    from neutrino_o11y.training.real_world_data import describe_logql, describe_traceql

    assert "JSON log parsing" in describe_logql('{job="nginx"} | json |= "error"')
    assert "error span filtering" in describe_traceql('{resource.service.name="edge" && status=error}')


def test_v5_early_stop_and_exact_number_grounding() -> None:
    from neutrino_o11y.training.inkling2_lora import should_early_stop
    from neutrino_o11y.training.real_world_data import (
        build_exact_number_grounding_traces,
        is_contaminated,
    )

    assert should_early_stop([0.05] * 5, min_train_loss=0.08, window=10) is False
    assert should_early_stop([0.20] * 5 + [0.05] * 5, min_train_loss=0.08, window=10) is False
    assert should_early_stop([0.07] * 10, min_train_loss=0.08, window=10) is True
    assert should_early_stop([0.01] * 10, min_train_loss=None, window=10) is False

    traces = build_exact_number_grounding_traces(count=18, seed=7)
    assert len(traces) == 18
    for rec in traces:
        assert is_contaminated(rec) is None
        # Final assistant message must cite the exact number returned by the tool, and stop in 1 tool round.
        assert rec["messages"][-1]["role"] == "assistant"
        assert not rec["messages"][-1].get("tool_calls")
        assert len([m for m in rec["messages"] if m["role"] == "tool"]) == 1


def test_inkling2_load_lora_and_chunked_dpo_sft_loss(tmp_path: Path) -> None:
    pytest.importorskip("mlx_vlm")
    import math
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten, tree_map

    from neutrino_o11y.training.inkling2_lora import (
        ALL_FADAPT_MODULES,
        ATTN_LORA_MODULES,
        _build_synthetic_model,
        attach_fadapt_lora,
        chunked_dpo_sft_loss,
        load_mlx_lora_weights,
        patch_inkling2_for_training,
        save_mlx_lora_adapter,
        sequence_target_logprob,
    )

    # 1. Round-trip save -> load across all 8 FADAPT01 modules (incl. mlp_gate & mlp_resid canonical keys)
    lm_src = _build_synthetic_model(dtype=mx.bfloat16)
    meta_src = attach_fadapt_lora(lm_src, target_modules=ALL_FADAPT_MODULES, rank=4, alpha=8.0, seed=11)
    for layer in lm_src.model.layers:
        layer.self_attn.rel_proj = (mx.random.normal(layer.self_attn.rel_proj.shape) * 0.05).astype(mx.bfloat16)
        for mod_name in ALL_FADAPT_MODULES:
            m = (
                getattr(layer.self_attn, mod_name)
                if mod_name in ATTN_LORA_MODULES
                else (layer.mlp.gate_lora if mod_name == "mlp_gate" else layer.mlp_resid_lora)
            )
            m.lora_b = (mx.random.normal(m.lora_b.shape) * 0.02).astype(mx.bfloat16)
    mx.eval(lm_src.trainable_parameters())

    adapter_dir = tmp_path / "lora_r4"
    save_mlx_lora_adapter(lm_src, adapter_dir, meta_src)

    lm_dst = _build_synthetic_model(dtype=mx.bfloat16)
    attach_fadapt_lora(lm_dst, target_modules=ALL_FADAPT_MODULES, rank=4, alpha=8.0, seed=99)
    load_info = load_mlx_lora_weights(lm_dst, adapter_dir, strict=True)
    assert load_info["loaded_tensors"] == meta_src["trainable_tensors"]
    assert load_info["missing_tensors"] == 0
    assert load_info["extra_tensors"] == 0

    src_flat = dict(tree_flatten(lm_src.trainable_parameters()))
    dst_flat = dict(tree_flatten(lm_dst.trainable_parameters()))
    for k in src_flat:
        assert float(mx.max(mx.abs(src_flat[k].astype(mx.float32) - dst_flat[k].astype(mx.float32))).item()) == 0.0

    # Shape mismatch must raise clearly
    lm_bad = _build_synthetic_model(dtype=mx.bfloat16)
    attach_fadapt_lora(lm_bad, target_modules=ALL_FADAPT_MODULES, rank=8, alpha=16.0, seed=1)
    with pytest.raises(ValueError, match="shape mismatch"):
        load_mlx_lora_weights(lm_bad, adapter_dir, strict=True)

    # 2. Verify sequence_target_logprob + chunked_dpo_sft_loss forward & VJP gradients
    # (Use float32 when running on MLX CPU device since GatherMM::eval requires float32 on CPU.)
    work_dtype = mx.float32 if mx.default_device() == mx.cpu else mx.bfloat16
    lm_work = _build_synthetic_model(dtype=work_dtype)
    attach_fadapt_lora(lm_work, target_modules=ALL_FADAPT_MODULES, rank=4, alpha=8.0, lora_dtype=work_dtype, seed=11)
    for layer in lm_work.model.layers:
        layer.self_attn.rel_proj = (mx.random.normal(layer.self_attn.rel_proj.shape) * 0.05).astype(work_dtype)
        for mod_name in ALL_FADAPT_MODULES:
            m = (
                getattr(layer.self_attn, mod_name)
                if mod_name in ATTN_LORA_MODULES
                else (layer.mlp.gate_lora if mod_name == "mlp_gate" else layer.mlp_resid_lora)
            )
            m.lora_b = (mx.random.normal(m.lora_b.shape) * 0.02).astype(work_dtype)
    mx.eval(lm_work.parameters())

    chosen_ids = mx.random.randint(0, 1000, (1, 32))
    rejected_ids = mx.random.randint(0, 1000, (1, 36))
    c_start, r_start = 16, 16

    with patch_inkling2_for_training():
        lm_work.eval()
        sum_lp, mean_lp, n_toks = sequence_target_logprob(lm_work, chosen_ids, c_start, use_checkpoint=False)
        _, ref_r_mean, _ = sequence_target_logprob(lm_work, rejected_ids, r_start, use_checkpoint=False)
        mx.eval(sum_lp, mean_lp, n_toks, ref_r_mean)
        assert int(n_toks.item()) == 32 - c_start
        assert float(sum_lp.item()) == pytest.approx(float(mean_lp.item()) * float(n_toks.item()), rel=1e-4)

        ref_c = float(mean_lp.item())
        ref_r = float(ref_r_mean.item())
        beta, sft_w = 1.0, 0.25

        # At pi == ref, DPO loss must equal ln(2) and margin must be 0
        lm_work.train()

        def _dpo_loss_fn(model):
            loss, _metrics = chunked_dpo_sft_loss(
                model,
                chosen_ids,
                c_start,
                rejected_ids,
                r_start,
                ref_c,
                ref_r,
                beta=beta,
                sft_weight=sft_w,
                use_checkpoint=True,
            )
            return loss

        loss_0, metrics_0 = chunked_dpo_sft_loss(
            lm_work, chosen_ids, c_start, rejected_ids, r_start, ref_c, ref_r,
            beta=beta, sft_weight=sft_w, use_checkpoint=False,
        )
        mx.eval(loss_0, metrics_0["loss_dpo"], metrics_0["dpo_margin"])
        assert float(metrics_0["dpo_margin"].item()) == pytest.approx(0.0, abs=1e-5)
        assert float(metrics_0["loss_dpo"].item()) == pytest.approx(math.log(2.0), abs=1e-5)

        val_joint, grads_joint = nn.value_and_grad(lm_work, _dpo_loss_fn)(lm_work)
        mx.eval(val_joint, grads_joint)
        assert math.isfinite(float(val_joint.item()))

        flat_g = tree_flatten(grads_joint)
        nz = sum(1 for _, g in flat_g if float(mx.max(mx.abs(g)).item()) > 0.0)
        assert nz == meta_src["trainable_tensors"]

        # Verify exact gradient parity with decomposed chosen/rejected chain-rule pass
        sig_neg = 0.5  # since z == 0
        w_c = -(beta * sig_neg + sft_w)
        w_r = +(beta * sig_neg)

        def _w_logp(model, ids, start, w):
            _, mp, _ = sequence_target_logprob(model, ids, start, use_checkpoint=True)
            return mx.array(w, dtype=mx.float32) * mp

        _, g_c = nn.value_and_grad(lm_work, _w_logp)(lm_work, chosen_ids, c_start, w_c)
        _, g_r = nn.value_and_grad(lm_work, _w_logp)(lm_work, rejected_ids, r_start, w_r)
        grads_decomp = tree_map(lambda a, b: a + b, g_c, g_r)
        mx.eval(grads_decomp)

        flat_j = dict(flat_g)
        flat_d = dict(tree_flatten(grads_decomp))
        max_diff = max(
            float(mx.max(mx.abs(flat_j[k].astype(mx.float32) - flat_d[k].astype(mx.float32))).item())
            for k in flat_j
        )
        assert max_diff < 1e-2


def test_rft_dpo_parsing_compaction_and_pair_construction() -> None:
    from neutrino_o11y.grading.procedural_env import generate_procedural_tasks
    from neutrino_o11y.training.rft_dpo import (
        _assert_apache_base_model,
        apply_gateway_compactors,
        build_rft_dpo_datasets,
        parse_inkling2_output,
    )

    # 1. Fermion §4.1 guard
    with pytest.raises(ValueError, match="LICENSE VIOLATION"):
        _assert_apache_base_model("neutrino-2-mac")

    # 2. Inkling-2 output parser (tool call w/ "args" + thinking strip + stop token)
    raw = (
        "<|message_model|><|content_thinking|>Need to query Loki metrics.<|end_message|>"
        '<|message_model|>query_loki_logs<|content_invoke_tool_json|>{"name":"query_loki_logs","args":{"query":"count_over_time({job=\\"x\\"}[5m])"}}<|end_message|>'
        "<|content_model_end_sampling|>"
    )
    msg = parse_inkling2_output(raw)
    assert msg["role"] == "assistant"
    assert msg["content"] == ""
    assert msg["reasoning_content"] == "Need to query Loki metrics."
    assert len(msg["tool_calls"]) == 1
    assert msg["tool_calls"][0]["function"]["name"] == "query_loki_logs"
    assert msg["tool_calls"][0]["function"]["arguments"] == {"query": 'count_over_time({job="x"}[5m])'}

    # Plain text response
    txt_msg = parse_inkling2_output("<|message_model|><|content_text|>Root cause is amber-ledger.<|end_message|><|content_model_end_sampling|>")
    assert txt_msg["content"] == "Root cause is amber-ledger."
    assert "tool_calls" not in txt_msg

    # Unclosed thinking block truncated at max_new_tokens must not leak into visible content
    trunc_msg = parse_inkling2_output("<|message_model|><|content_thinking|>Need convert UnixNano to ms...")
    assert trunc_msg["content"] == ""
    assert "UnixNano" in trunc_msg["reasoning_content"]

    # 3. Pair construction across mixed pass/fail, all-fail (oracle fallback), and all-pass
    tools = [{"type": "function", "function": {"name": "query_loki_logs", "parameters": {}}}]
    base_msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "How many errors?"},
    ]
    good_call = {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "query_loki_logs", "arguments": {"query": "sum(count_over_time({app=\"a\"}[1h]))"}}}]}
    bad_call = {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "query_loki_logs", "arguments": {"query": "{app=\"a\"}", "limit": 50}}}]}
    good_final = {"role": "assistant", "content": "Exact count is 412."}
    bad_final = {"role": "assistant", "content": "There are 50 errors."}
    tool_resp_good = {"role": "tool", "tool_call_id": "c1", "name": "query_loki_logs", "content": '{"result":412}'}
    tool_resp_bad = {"role": "tool", "tool_call_id": "c2", "name": "query_loki_logs", "content": '{"returned_lines":50}'}

    rollout_records = [
        # Mixed pass + fail -> on-policy DPO pair aligned at shared diverging turn 2
        {
            "task_id": "t-mixed",
            "category": "logql_aggregate",
            "tools": tools,
            "oracle_messages": base_msgs + [good_call, tool_resp_good, good_final],
            "rollouts": [
                {"temperature": 0.2, "messages": base_msgs + [bad_call, tool_resp_bad, bad_final], "passed": False, "score": 0.0, "failed_checks": ["truncated_count"]},
                {"temperature": 0.6, "messages": base_msgs + [good_call, tool_resp_good, good_final], "passed": True, "score": 1.0, "failed_checks": []},
            ],
        },
        # All fail -> oracle fallback DPO pair + oracle SFT fallback
        {
            "task_id": "t-allfail",
            "category": "tempo_trace_ms",
            "tools": tools,
            "oracle_messages": base_msgs + [good_call, tool_resp_good, good_final],
            "rollouts": [
                {"temperature": 0.2, "messages": base_msgs + [bad_call, tool_resp_bad, bad_final], "passed": False, "score": 0.25, "failed_checks": ["wrong_unit_ns"]},
                {"temperature": 0.6, "messages": base_msgs + [bad_call, tool_resp_bad, bad_final], "passed": False, "score": 0.0, "failed_checks": ["truncated_trace_id"]},
            ],
        },
        # All pass -> no DPO pair, kept in SFT pool
        {
            "task_id": "t-allpass",
            "category": "dashboard_extend",
            "tools": tools,
            "oracle_messages": base_msgs + [good_call, tool_resp_good, good_final],
            "rollouts": [
                {"temperature": 0.2, "messages": base_msgs + [good_call, tool_resp_good, good_final], "passed": True, "score": 1.0, "failed_checks": []},
            ],
        },
    ]

    replay = [{"id": "rep-1", "source": "NousResearch/hermes-function-calling-v1", "task_category": "replay", "tools": tools, "messages": base_msgs + [good_final]}]
    train_pairs, valid_pairs, rft_sft, stats = build_rft_dpo_datasets(
        rollout_records, replay_records=replay, max_oracle_fraction=1.0, val_fraction=0.0, seed=42
    )
    assert len(train_pairs) == 2
    assert len(valid_pairs) == 0
    assert stats["dpo_on_policy_pairs"] == 1
    assert stats["dpo_oracle_pairs"] == 1
    assert stats["sft_on_policy_trajs"] == 2
    assert stats["sft_oracle_trajs"] == 1
    assert stats["sft_replay_examples"] == 1
    assert stats["replan_flags"]["all_zero_pass"] is False
    assert stats["replan_flags"]["above_95_pass"] is False

    by_task = {p["task_id"]: p for p in train_pairs}
    # Shared-prefix diverging turn alignment catches exact tool-call mistake at turn 2!
    assert by_task["t-mixed"]["alignment"] == "shared_prefix_turn_2"
    assert by_task["t-mixed"]["chosen"]["messages"][-1]["tool_calls"][0]["function"]["arguments"] == {"query": 'sum(count_over_time({app="a"}[1h]))'}
    assert by_task["t-mixed"]["rejected"]["messages"][-1]["tool_calls"][0]["function"]["arguments"] == {"query": '{app="a"}', "limit": 50}
    # Hardest negative (score 0.25) chosen over score 0.0
    assert by_task["t-allfail"]["chosen_source"] == "oracle_fallback"
    assert by_task["t-allfail"]["rejected_failed_checks"] == ["wrong_unit_ns"]

    # 4. Verify live compatibility with ProceduralO11yEnv + Stage 2 gateway compactors (idempotent)
    tasks = generate_procedural_tasks(seed=2026, n_per_category=1)
    assert len(tasks) >= 4
    for task in tasks:
        sess = task.reset()
        oracle = task.oracle_trajectory()
        assert oracle and oracle[-1]["role"] == "assistant"
        for m in oracle:
            if m.get("role") == "tool":
                c1 = apply_gateway_compactors(m["content"])
                c2 = apply_gateway_compactors(c1)
                assert c1 == c2
        assert sess is not None


def test_wave12_multi_pair_oracle_cap_replay_and_layer_probe(tmp_path: Path) -> None:
    from neutrino_o11y.training.rft_dpo import (
        DEFAULT_TEMPERATURES,
        build_rft_dpo_datasets,
        load_clean_replay,
        max_turns_for_category,
    )

    assert DEFAULT_TEMPERATURES == (0.2, 0.7, 0.9)
    assert max_turns_for_category("multi_signal_rca") == 8
    assert max_turns_for_category("promql_query") == 6
    assert max_turns_for_category("dashboard_extend") == 8

    tools = [{"type": "function", "function": {"name": "query_prometheus", "parameters": {}}}]
    base = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Query p99 latency."}]
    pass_msg = {"role": "assistant", "content": "p99 is 0.42s."}
    fail_a = {"role": "assistant", "content": "p99 is 99.0s."}
    fail_b = {"role": "assistant", "content": "Used rate() on a gauge and got 0."}
    fail_dup = {"role": "assistant", "content": "p99 is 99.0s."}  # duplicate of fail_a

    # 2 on-policy mixed tasks each with 2 distinct fails (+ 1 dup) -> 4 on-policy DPO pairs
    # 5 all-fail tasks -> raw 5 oracle pairs, MUST be capped to <= 35% of total (floor(4 * 0.35 / 0.65) = 2!)
    rollout_records = [
        {
            "task_id": f"op-{i}",
            "category": "promql_query",
            "tools": tools,
            "oracle_messages": base + [pass_msg],
            "rollouts": [
                {"temperature": 0.2, "messages": base + [pass_msg], "passed": True, "score": 1.0, "failed_checks": []},
                {"temperature": 0.7, "messages": base + [fail_a], "passed": False, "score": 0.5, "failed_checks": ["wrong_num"]},
                {"temperature": 0.9, "messages": base + [fail_b], "passed": False, "score": 0.1, "failed_checks": ["rate_on_gauge"]},
                {"temperature": 0.9, "messages": base + [fail_dup], "passed": False, "score": 0.4, "failed_checks": ["dup"]},
            ],
        }
        for i in range(2)
    ] + [
        {
            "task_id": f"or-{i}",
            "category": ["dashboard_extend", "logql_aggregate", "tempo_trace_ms", "multi_signal_rca", "promql_query"][i],
            "tools": tools,
            "oracle_messages": base + [pass_msg],
            "rollouts": [
                {"temperature": 0.2, "messages": base + [fail_a], "passed": False, "score": 0.2, "failed_checks": ["f1"]},
                {"temperature": 0.7, "messages": base + [fail_b], "passed": False, "score": 0.0, "failed_checks": ["f2"]},
            ],
        }
        for i in range(5)
    ]

    train_p, val_p, sft, stats = build_rft_dpo_datasets(
        rollout_records,
        replay_records=[],
        max_pairs_per_task=2,
        max_oracle_fraction=0.35,
        val_fraction=0.0,
        seed=12,
    )
    assert len(val_p) == 0
    assert stats["dpo_on_policy_pairs"] == 4
    assert stats["dpo_oracle_pairs_raw"] == 5
    assert stats["dpo_oracle_cap_applied"] is True
    assert stats["dpo_oracle_pairs"] == 2
    assert stats["dpo_oracle_pairs_dropped_for_cap"] == 3
    assert stats["dpo_oracle_fraction"] <= 0.35
    assert len(train_p) == 6
    assert len({p["id"] for p in train_p}) == 6

    # Verify 30% clean replay loader + contamination safety
    replay_file = tmp_path / "replay.jsonl"
    rows = [
        {
            "id": f"rep-{i}",
            "source": "NousResearch/hermes-function-calling-v1",
            "task_category": "general_tool_replay",
            "tools": tools,
            "messages": [{"role": "user", "content": f"Clean nginx metric check #{i}"}, {"role": "assistant", "content": f"Done {i}"}],
        }
        for i in range(50)
    ]
    replay_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    loaded = load_clean_replay(replay_file, ratio=0.30, n_primary=70, seed=42)
    assert len(loaded) == 30  # 30 / (70 + 30) == 0.30 exact

    # Verify probe_best_train_layers unfreezes ONLY lora_a/lora_b in chosen range
    pytest.importorskip("mlx_vlm")
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from neutrino_o11y.training.inkling2_lora import (
        ALL_FADAPT_MODULES,
        _build_synthetic_model,
        attach_fadapt_lora,
        probe_best_train_layers,
    )

    work_dtype = mx.float32 if mx.default_device() == mx.cpu else mx.bfloat16
    lm = _build_synthetic_model(dtype=work_dtype)
    attach_fadapt_lora(lm, target_modules=ALL_FADAPT_MODULES, rank=4, alpha=8.0, lora_dtype=work_dtype, seed=7)
    for layer in lm.model.layers:
        layer.self_attn.rel_proj = (mx.random.normal(layer.self_attn.rel_proj.shape) * 0.05).astype(work_dtype)
    mx.eval(lm.parameters())

    sample_ids = [10] * 24
    chosen_layers, probe_res = probe_best_train_layers(
        lm,
        sample_ids,
        sample_start=12,
        candidates=((2, 5), (4, 5)),
        max_peak_gb=100.0,
        max_step_seconds=100.0,
        use_checkpoint=False,
    )
    assert chosen_layers == [2, 3, 4, 5]
    assert len(probe_res) == 1
    assert probe_res[0]["within_budget"] is True
    trainable_keys = [k for k, _ in tree_flatten(lm.trainable_parameters())]
    assert trainable_keys and all(k.endswith((".lora_a", ".lora_b")) for k in trainable_keys)
    assert all(f"layers.{i}." not in k for k in trainable_keys for i in (0, 1))


def test_wave14_weighted_interleaving_and_dashboard_turn_budget() -> None:
    from collections import Counter
    from types import SimpleNamespace

    from neutrino_o11y.training.rft_dpo import (
        interleave_tasks_weighted,
        max_turns_for_category,
        parse_category_weights,
    )

    assert max_turns_for_category("dashboard_extend") == 8
    assert max_turns_for_category("multi_signal_rca") == 8
    assert max_turns_for_category("logql_aggregate") == 6
    assert max_turns_for_category("promql_query") == 6
    assert max_turns_for_category("tempo_trace_ms") == 6

    w = parse_category_weights(
        "dashboard_extend=0.35,logql_aggregate=0.25,multi_signal_rca=0.20,promql_query=0.10,tempo_trace_ms=0.10"
    )
    assert sum(w.values()) == pytest.approx(1.0)

    # Mock 380-task env pool matching Wave 14 counts
    counts_pool = {
        "dashboard_extend": 100,
        "logql_aggregate": 80,
        "multi_signal_rca": 80,
        "promql_query": 60,
        "tempo_trace_ms": 60,
    }
    raw = [
        SimpleNamespace(category=cat, idx=i)
        for cat, n in counts_pool.items()
        for i in range(n)
    ]
    ordered = interleave_tasks_weighted(raw, weights=w)
    assert len(ordered) == 380

    # Any 70-task prefix (wall-clock cap!) closely tracks 35/25/20/10/10
    prefix_counts = Counter(t.category for t in ordered[:70])
    assert 23 <= prefix_counts["dashboard_extend"] <= 26
    assert 16 <= prefix_counts["logql_aggregate"] <= 19
    assert 13 <= prefix_counts["multi_signal_rca"] <= 15
    assert 6 <= prefix_counts["promql_query"] <= 8
    assert 6 <= prefix_counts["tempo_trace_ms"] <= 8

    # Within-category order preserved deterministically
    dash_idxs = [t.idx for t in ordered if t.category == "dashboard_extend"]
    assert dash_idxs == list(range(100))

    # Invalid weights rejected clearly
    with pytest.raises(ValueError, match="expected 'category=weight'"):
        parse_category_weights("dashboard_extend:0.5")
    with pytest.raises(ValueError, match="positive"):
        parse_category_weights("dashboard_extend=0")


def test_wave15_max_seq_probe_and_dashboard_train_priority() -> None:
    from neutrino_o11y.training.rft_dpo import build_rft_dpo_datasets

    # 1. Dashboard pairs stay 100% in train when count < 6 (prioritize_train_categories)
    tools = [{"type": "function", "function": {"name": "patch_dashboard", "parameters": {}}}]
    base = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Add peak panel."}]
    ok_msg = {"role": "assistant", "content": "Patched with max_over_time(x[$__range])."}
    bad_msg = {"role": "assistant", "content": "Used bare max(x)."}
    recs = [
        {
            "task_id": f"d-{i}",
            "category": "dashboard_extend",
            "tools": tools,
            "oracle_messages": base + [ok_msg],
            "rollouts": [
                {"temperature": 0.2, "messages": base + [ok_msg], "passed": True, "score": 1.0, "failed_checks": []},
                {"temperature": 0.7, "messages": base + [bad_msg], "passed": False, "score": 0.3, "failed_checks": ["missing_range"]},
            ],
        }
        for i in range(5)
    ] + [
        {
            "task_id": f"l-{i}",
            "category": "logql_aggregate",
            "tools": tools,
            "oracle_messages": base + [ok_msg],
            "rollouts": [
                {"temperature": 0.2, "messages": base + [ok_msg], "passed": True, "score": 1.0, "failed_checks": []},
                {"temperature": 0.7, "messages": base + [bad_msg], "passed": False, "score": 0.2, "failed_checks": ["trunc"]},
            ],
        }
        for i in range(5)
    ]
    train_p, val_p, _, stats = build_rft_dpo_datasets(recs, replay_records=[], val_fraction=0.2, seed=42)
    assert stats["dpo_train_by_category"]["dashboard_extend"] == 5
    assert stats["dpo_valid_by_category"].get("dashboard_extend", 0) == 0
    assert stats["dpo_valid_by_category"]["logql_aggregate"] == 1
    assert len(train_p) == 9 and len(val_p) == 1

    # 2. Verify probe_max_seq_for_layers + log_surviving_pair_counts on synthetic Inkling-2
    pytest.importorskip("mlx_vlm")
    import mlx.core as mx
    from neutrino_o11y.training.inkling2_lora import (
        ALL_FADAPT_MODULES,
        _build_synthetic_model,
        attach_fadapt_lora,
        log_surviving_pair_counts,
        probe_max_seq_for_layers,
    )

    work_dtype = mx.float32 if mx.default_device() == mx.cpu else mx.bfloat16
    lm = _build_synthetic_model(dtype=work_dtype)
    attach_fadapt_lora(lm, target_modules=ALL_FADAPT_MODULES, rank=4, alpha=8.0, lora_dtype=work_dtype, seed=5)
    for layer in lm.model.layers:
        layer.self_attn.rel_proj = (mx.random.normal(layer.self_attn.rel_proj.shape) * 0.05).astype(work_dtype)
    mx.eval(lm.parameters())

    chosen_seq, res = probe_max_seq_for_layers(
        lm,
        train_layers=(4, 5),
        candidate_seqs=(48, 32),
        max_mem_gb=100.0,
        completion_tokens=16,
        use_checkpoint=False,
    )
    assert chosen_seq == 48
    assert res[0]["within_budget"] is True
    counts = log_surviving_pair_counts(
        [{"task_category": "dashboard_extend"}, {"task_category": "dashboard_extend"}, {"task_category": "logql_aggregate"}],
        kept_indices=[0, 2],
        label="test",
    )
    assert counts == {"dashboard_extend": 1, "logql_aggregate": 1}


def test_serve_mlx_kv_prefix_cache_planning_and_reporting() -> None:
    from neutrino_o11y.training.serve_mlx import longest_common_prefix_len, plan_prefix_cache_step

    # Exact LCP
    assert longest_common_prefix_len([1, 2, 3, 4], [1, 2, 3, 9, 10]) == 3
    assert longest_common_prefix_len([], [1, 2]) == 0

    # Pure append -> reuse all cached tokens, trim 0
    assert plan_prefix_cache_step([1, 2, 3], [1, 2, 3, 4, 5], can_trim=True) == (3, 0)
    # Identical prompt -> leave at least 1 token to feed
    assert plan_prefix_cache_step([1, 2, 3], [1, 2, 3], can_trim=True) == (2, 1)
    # Diverged suffix w/ trim allowed -> trim exact delta
    assert plan_prefix_cache_step([1, 2, 3, 4, 5], [1, 2, 3, 9, 10], can_trim=True) == (3, 2)
    # Diverged suffix w/ trim disallowed -> full reset
    assert plan_prefix_cache_step([1, 2, 3, 4, 5], [1, 2, 3, 9, 10], can_trim=False) == (0, 0)
    # No shared prefix -> full reset
    assert plan_prefix_cache_step([1, 2], [9, 8, 7], can_trim=True) == (0, 0)

    # Verify cached_tokens reported in usage.prompt_tokens_details and timings + context_length_exceeded -> 400
    class CachedFakeBackend:
        model_id = "qwen3-8b-test"
        model_path = "fake"
        kv_prefix_cache = True
        _model = object()
        _cached_tokens = [1, 2, 3, 4]
        _max_position_embeddings = 40960
        _lock = None

        def generate_sync(self, messages, tools, max_tokens, temperature, top_p):
            if any(m.get("content") == "OVERFLOW" for m in messages):
                raise ValueError("context_length_exceeded: prompt length 50000 >= 40960")
            return {
                "raw_output": '<tool_call>{"name":"query_prometheus","arguments":{"expr":"up"}}</tool_call>',
                "prompt_tokens": 120,
                "cached_tokens": 96,
                "completion_tokens": 14,
                "elapsed_seconds": 0.2,
            }

    client = TestClient(create_app(CachedFakeBackend()))
    h = client.get("/health").json()
    assert h["kv_prefix_cache"] is True
    assert h["max_position_embeddings"] == 40960

    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200
    body = r.json()
    assert body["usage"]["prompt_tokens_details"]["cached_tokens"] == 96
    assert body["timings"]["cached_tokens"] == 96

    r_err = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "OVERFLOW"}]})
    assert r_err.status_code == 400
    assert r_err.json()["error"]["code"] == "context_length_exceeded"


def test_serve_mlx_inkling2_detection_parser_scale_and_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    from neutrino_o11y.training import inkling2_lora, rft_dpo
    from neutrino_o11y.training.serve_mlx import (
        MLXBackend,
        detect_model_arch,
        normalize_messages_for_template,
        prompt_cache_offset,
    )

    # 1. Arch detection from config.json, repo string, override, and fallback.
    ink_dir = tmp_path / "custom-local-ckpt"
    ink_dir.mkdir()
    (ink_dir / "config.json").write_text(
        json.dumps({"model_type": "inkling2", "text_config": {"model_type": "inkling2_loop_text", "model_max_length": 1048576}}),
        encoding="utf-8",
    )
    assert detect_model_arch(str(ink_dir)) == "inkling2"
    assert MLXBackend(str(ink_dir))._read_max_position_embeddings(str(ink_dir)) == 1048576
    assert detect_model_arch("org/Inkling-2-Mini-MLX-4bit") == "inkling2"
    assert detect_model_arch("org/Qwen3-8B-MLX-4bit") == "qwen"
    assert detect_model_arch("org/Qwen3-8B-MLX-4bit", arch="inkling2") == "inkling2"
    assert detect_model_arch(str(ink_dir), arch="qwen") == "qwen"
    with pytest.raises(ValueError, match="Unsupported arch"):
        detect_model_arch(str(ink_dir), arch="invalid")

    # 2. Inkling-2 parser converts tool args to OpenAI JSON strings and strips thinking/stop tokens.
    raw_ink_tool = (
        "<|message_model|><|content_thinking|>plan query<|end_message|>"
        '<|message_model|>query_prometheus<|content_invoke_tool_json|>'
        '{"name":"query_prometheus","args":{"expr":"up","limit":5}}'
        "<|end_message|><|content_model_end_sampling|>"
    )
    txt, tcs = parse_model_output(raw_ink_tool, strip_thinking=True, arch="inkling2")
    assert txt == ""
    assert len(tcs) == 1
    assert tcs[0]["function"]["name"] == "query_prometheus"
    assert isinstance(tcs[0]["function"]["arguments"], str)
    assert json.loads(tcs[0]["function"]["arguments"]) == {"expr": "up", "limit": 5}

    txt_keep, _ = parse_model_output(raw_ink_tool, strip_thinking=False, arch="inkling2")
    assert "<think>plan query</think>" in txt_keep

    raw_ink_text = (
        "<|message_model|><|content_thinking|>draft<|end_message|>"
        "<|message_model|><|content_text|>All targets healthy.<|end_message|>"
        "<|content_model_end_sampling|>"
    )
    vis, tcs_empty = parse_model_output(raw_ink_text, strip_thinking=True, arch="inkling2")
    assert vis == "All targets healthy."
    assert tcs_empty == []

    # Qwen default behavior untouched.
    q_txt, q_tcs = parse_model_output('<think>r</think><tool_call>{"name":"list_datasources","arguments":{}}</tool_call>')
    assert q_txt == ""
    assert len(q_tcs) == 1 and q_tcs[0]["function"]["name"] == "list_datasources"

    # 3. prompt_cache_offset handles both Qwen KVCache and Inkling-2 CacheList.
    assert prompt_cache_offset([SimpleNamespace(offset=128)]) == 128
    assert prompt_cache_offset([SimpleNamespace(caches=[SimpleNamespace(offset=256), SimpleNamespace()])]) == 256
    assert prompt_cache_offset([]) is None

    # 4. Prompt normalization handles JSON-string args & content=None cleanly.
    normed = normalize_messages_for_template(
        [
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "fn", "arguments": '{"a":1}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "{}"},
        ]
    )
    assert normed[0]["content"] == ""
    assert normed[0]["tool_calls"][0]["function"]["arguments"] == {"a": 1}

    # 5. Adapter scale override forwards exact scale=0.25 (alpha=8.0 for r=32) instead of config scale=2.0.
    ad_dir = tmp_path / "ink-adapter"
    ad_dir.mkdir()
    (ad_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "lora_parameters": {"rank": 32, "alpha": 64.0, "scale": 2.0, "keys": ["q_proj", "mlp_gate", "mlp_resid"]},
                "layers": [0, 1],
            }
        ),
        encoding="utf-8",
    )
    captured: dict = {}
    monkeypatch.setattr(
        inkling2_lora,
        "attach_fadapt_lora",
        lambda lm, layer_ids=None, target_modules=(), rank=8, alpha=16.0: captured.update(
            {"layers": layer_ids, "keys": target_modules, "rank": rank, "alpha": alpha}
        ),
    )
    monkeypatch.setattr(
        inkling2_lora,
        "load_mlx_lora_weights",
        lambda lm, path, strict=True: captured.update({"loaded_path": str(path), "strict": strict}) or {"loaded_tensors": 12},
    )
    monkeypatch.setattr(rft_dpo, "_set_lora_scale", lambda lm, s: captured.update({"set_scale": s}))

    b_override = MLXBackend(str(ink_dir), adapter_path=str(ad_dir), adapter_scale=0.25)
    b_override._model = object()
    b_override._load_inkling2_adapter()
    assert captured["rank"] == 32
    assert captured["alpha"] == pytest.approx(8.0)
    assert captured["set_scale"] == pytest.approx(0.25)
    assert captured["layers"] == [0, 1]
    assert captured["keys"] == ("q_proj", "mlp_gate", "mlp_resid")
    assert captured["strict"] is True
    assert b_override._resolved_adapter_scale == pytest.approx(0.25)

    captured.clear()
    b_cfg = MLXBackend(str(ink_dir), adapter_path=str(ad_dir))
    b_cfg._model = object()
    b_cfg._load_inkling2_adapter()
    assert captured["alpha"] == pytest.approx(64.0)
    assert captured["set_scale"] == pytest.approx(2.0)

    b_bad = MLXBackend(str(ink_dir), adapter_path=str(ad_dir), adapter_scale=0.0)
    b_bad._model = object()
    with pytest.raises(ValueError, match="adapter_scale must be > 0"):
        b_bad._load_inkling2_adapter()

    # 6. OpenAI endpoint with Inkling-2 backend reports arch/scale and emits string tool args.
    class FakeInkBackend:
        model_id = "inkling2-mini-test"
        model_path = str(ink_dir)
        arch = "inkling2"
        adapter_path = str(ad_dir)
        _resolved_adapter_scale = 0.25
        kv_prefix_cache = True
        _model = object()
        _cached_tokens: list[int] = []
        _max_position_embeddings = 131072
        _lock = None

        def generate_sync(self, messages, tools, max_tokens, temperature, top_p):
            return {
                "raw_output": raw_ink_tool,
                "prompt_tokens": 50,
                "cached_tokens": 0,
                "completion_tokens": 20,
                "elapsed_seconds": 0.4,
            }

    client = TestClient(create_app(FakeInkBackend()))
    h = client.get("/health").json()
    assert h["arch"] == "inkling2"
    assert h["adapter_scale"] == pytest.approx(0.25)
    assert h["max_position_embeddings"] == 131072

    resp = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "check"}]})
    assert resp.status_code == 200
    msg = resp.json()["choices"][0]["message"]
    assert resp.json()["choices"][0]["finish_reason"] == "tool_calls"
    assert msg["content"] is None
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"expr": "up", "limit": 5}

    serve_src = (REPO_ROOT / "src" / "neutrino_o11y" / "training" / "serve_mlx.py").read_text(encoding="utf-8")
    assert "/Users/" not in serve_src


def test_serve_mlx_inkling2_chunked_prefill_and_snapshot_parity_cpu() -> None:
    pytest.importorskip("mlx_vlm")
    import mlx.core as mx
    from neutrino_o11y.training.inkling2_lora import _build_synthetic_model
    from neutrino_o11y.training.serve_mlx import (
        MLXBackend,
        chunked_prefill_inkling2,
        prompt_cache_offset,
        restore_inkling2_cache,
        snapshot_inkling2_cache,
    )

    mx.set_default_device(mx.cpu)
    lm = _build_synthetic_model(dtype=mx.float32)
    lm.eval()

    # Prompt length 22 exceeds synthetic sliding_window_size=16 so wrap-around offset math is verified!
    p1_ids = list(range(10, 32))
    # Turn 2 keeps exact Turn 1 prompt prefix (22 tokens) and diverges after it (simulating stripped thinking).
    p2_ids = list(p1_ids) + [77, 88, 99, 101, 102, 103]

    # 1. Ground-truth single-pass logits on Turn 1 and Turn 2.
    c_ref1 = lm.make_cache()
    ref1_logits = lm(mx.array([p1_ids], dtype=mx.int32), cache=c_ref1).logits[:, -1, :]
    mx.eval(ref1_logits)

    c_ref2 = lm.make_cache()
    ref2_logits = lm(mx.array([p2_ids], dtype=mx.int32), cache=c_ref2).logits[:, -1, :]
    mx.eval(ref2_logits)

    # 2. Chunked prefill (step=5, skip_logits=True) + snapshot at len(p1_ids)-1 + final 1-token logits.
    c_chunk = lm.make_cache()
    n_chunks = chunked_prefill_inkling2(lm, c_chunk, p1_ids[:-1], prefill_step_size=5)
    assert n_chunks == 5  # ceil(21 / 5)
    assert prompt_cache_offset(c_chunk) == len(p1_ids) - 1

    snaps, snap_bytes = snapshot_inkling2_cache(c_chunk)
    assert snaps is not None and snap_bytes > 0

    got1_logits = lm(mx.array([p1_ids[-1:]], dtype=mx.int32), cache=c_chunk).logits[:, -1, :]
    mx.eval(got1_logits)
    assert float(mx.max(mx.abs(ref1_logits - got1_logits)).item()) < 1e-4

    # Simulate in-place decode mutations on c_chunk (must NOT corrupt the saved snapshot!).
    lm(mx.array([[555, 666, 777]], dtype=mx.int32), cache=c_chunk, skip_logits=True)
    mx.eval(c_chunk[0].state[0][0])

    # 3. Restore snapshot into a fresh cache and chunked-prefill ONLY Turn 2 delta.
    c_turn2 = lm.make_cache()
    assert restore_inkling2_cache(c_turn2, snaps) is True
    assert prompt_cache_offset(c_turn2) == len(p1_ids) - 1

    delta = p2_ids[len(p1_ids) - 1 :]
    chunked_prefill_inkling2(lm, c_turn2, delta[:-1], prefill_step_size=4)
    got2_logits = lm(mx.array([delta[-1:]], dtype=mx.int32), cache=c_turn2).logits[:, -1, :]
    mx.eval(got2_logits)
    assert float(mx.max(mx.abs(ref2_logits - got2_logits)).item()) < 1e-4

    # 4. End-to-end MLXBackend._generate_inkling2_sync verifies cached_tokens > 0 on Turn 2 divergence.
    class FakeTok:
        eos_token_id = 999
        unk_token_id = 0

        def decode(self, ids, skip_special_tokens=False):
            return f"<toks:{len(ids)}>"

    backend = MLXBackend("org/Inkling-2-Mini-MLX-4bit", prefill_step_size=5)
    backend._model = lm
    backend._tokenizer = FakeTok()
    backend._stop_token_ids = {999}

    r1 = backend._generate_inkling2_sync(p1_ids, eff_max_tokens=3, temperature=0.0, top_p=1.0)
    assert r1["cached_tokens"] == 0
    assert r1["completion_tokens"] == 3
    assert len(backend._prompt_snapshot_tokens) == len(p1_ids) - 1

    r2 = backend._generate_inkling2_sync(p2_ids, eff_max_tokens=2, temperature=0.0, top_p=1.0)
    assert r2["cached_tokens"] == len(p1_ids) - 1  # Reused full Turn 1 prompt despite diverged assistant tokens!
    assert r2["completion_tokens"] == 2











