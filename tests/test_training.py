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




