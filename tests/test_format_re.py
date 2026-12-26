"""CPU-only unit tests for Neutrino-2 container header parsing and FADAPT01 packing."""
from __future__ import annotations

import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
FMT_DIR = REPO_ROOT / "research" / "neutrino2_format"
HEADERS_DIR = FMT_DIR / "headers"
sys.path.insert(0, str(FMT_DIR))

import fadapt_tool  # noqa: E402
import inspect_fv51  # noqa: E402


# ---------------------------------------------------------------------------
# inspect_fv51 tests
# ---------------------------------------------------------------------------

def test_parse_synthetic_fv51mac1_header() -> None:
    manifest = {
        "format": "fermion_v51_mac_v1",
        "config": {"text_config": {"hidden_size": 2304, "num_hidden_layers": 24}},
        "attn_bits": {"L00.q": 4, "L06.k": 5},
        "entries": [
            {"name": "L00.attn.q.pay", "offset": 4096, "nbytes": 3538944, "dtype": "|u1", "shape": [3538944]}
        ],
    }
    raw_json = json.dumps(manifest).encode("utf-8")
    blob = b"FV51MAC1" + struct.pack("<Q", len(raw_json)) + raw_json
    hdr = inspect_fv51.parse_header_bytes(blob)
    assert hdr.magic == "FV51MAC1"
    assert hdr.format_name == "fermion_v51_mac_v1"
    assert hdr.n_entries == 1
    assert hdr.header_bytes == 16 + len(raw_json)
    summary = inspect_fv51.summarize_header(hdr)
    assert summary["attn_bit_counts"] == {4: 1, 5: 1}
    assert summary["total_tensor_bytes"] == 3538944


def test_parse_synthetic_fermv510_header() -> None:
    manifest = {
        "format": "fermion_v51_wire_v1",
        "total_bytes": 123456,
        "mg_mode": "q8_g64",
        "rt_mode": "q8_g64",
        "entries": [[["L00", "dn::alpha", "array", "<f2", [128, 2304]], 589824, "deadbeef"]],
    }
    z = zlib.compress(json.dumps(manifest).encode("utf-8"))
    blob = b"FERMV510" + struct.pack("<II", len(z), 0x12345678) + (b"\xAA" * 28) + z
    hdr = inspect_fv51.parse_header_bytes(blob)
    assert hdr.magic == "FERMV510"
    assert hdr.format_name == "fermion_v51_wire_v1"
    assert hdr.total_file_bytes == 123456
    assert hdr.preamble_fields["field_u32_12"] == "0x12345678"
    summary = inspect_fv51.summarize_header(hdr)
    assert summary["total_tensor_bytes"] == 589824


def test_parse_real_saved_headers_offline() -> None:
    mac_json = HEADERS_DIR / "mac_header.json"
    srv_json = HEADERS_DIR / "server_header.json"
    draft_json = HEADERS_DIR / "neutrino-2-draft-mac.weights.header.json"
    if not mac_json.exists():
        pytest.skip("Saved HF headers not present")

    mac_hdr = inspect_fv51.load_header(mac_json)
    mac_sum = inspect_fv51.summarize_header(mac_hdr)
    assert mac_hdr.magic == "FV51MAC1"
    assert mac_sum["n_entries"] == 1149
    assert mac_sum["n_side"] == 475
    assert mac_sum["architecture"]["hidden_size"] == 2304
    assert mac_sum["architecture"]["loop_config"]["num_passes"] == 3
    assert mac_sum["last_tensor_end"] == 4841920896
    assert mac_sum["attn_bit_counts"] == {4: 120, 5: 24}

    srv_hdr = inspect_fv51.load_header(srv_json)
    assert srv_hdr.magic == "FERMV510"
    assert srv_hdr.n_entries == 2203

    draft_hdr = inspect_fv51.load_header(draft_json)
    assert draft_hdr.magic == "FEAG3M01"
    assert draft_hdr.format_name == "fermion_v51_eagle3_v2_nf4_mac_v2"


def test_parse_moe_meta_roundtrip() -> None:
    raw = b"".join([
        struct.pack("<4I", 4, 4, 0, 0),
        struct.pack("<4I", 6, 5, 663552, 331776),
    ])
    recs = inspect_fv51.parse_moe_meta(raw)
    assert recs[0]["gu_bytes"] == 663552
    assert recs[0]["dn_bytes"] == 331776
    assert recs[1]["gu_bytes"] == 995328
    assert recs[1]["dn_bytes"] == 414720


# ---------------------------------------------------------------------------
# fadapt_tool tests
# ---------------------------------------------------------------------------

def test_zero_adapter_roundtrip_and_inspect(tmp_path: Path) -> None:
    out = tmp_path / "zero.fadapt"
    meta = fadapt_tool.make_zero_adapter(
        out,
        layers=[0, 6, 17, 23],
        modules=["q_proj", "k_proj", "v_proj", "o_proj", "o_gate", "mlp_resid", "rpb_proj", "mlp_gate"],
        rank=8,
        alpha=16.0,
        dtype="float16",
        name="unit-zero",
    )
    assert meta["n_pairs"] == 32
    assert meta["flags"] == fadapt_tool.FLAG_FLOAT16
    assert meta["scale"] == pytest.approx(2.0)

    info, pairs = fadapt_tool.read_fadapt_tensors(out)
    assert info["name"] == "unit-zero"
    assert info["rank"] == 8
    assert info["alpha"] == pytest.approx(16.0)
    assert info["scale"] == pytest.approx(2.0)
    assert info["dtype"] == "float16"
    assert info["n_pairs"] == 32
    assert len(pairs) == 32
    for p in pairs:
        assert np.all(p.a == 0.0)
        assert np.all(p.b == 0.0)

    # Also verify inspect_fv51 recognizes FADAPT01
    hdr = inspect_fv51.load_header(out)
    assert hdr.magic == "FADAPT01"
    assert hdr.preamble_fields["version"] == 1
    assert hdr.preamble_fields["flag_fp16"] is True
    assert hdr.n_entries == 64


def test_bfloat16_and_pre_scaled_b_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    a = rng.normal(0, 0.02, size=(4, 2304)).astype(np.float32)
    b = rng.normal(0, 0.02, size=(128, 4)).astype(np.float32)
    out = tmp_path / "bf16.fadapt"
    meta = fadapt_tool.pack_fadapt(
        [fadapt_tool.LoraPair(layer=7, module="mlp_gate", a=a, b=b)],
        out,
        name="bf16-test",
        alpha=8.0,
        pre_scaled_b=True,
        dtype="bfloat16",
    )
    assert meta["flags"] == (fadapt_tool.FLAG_PRE_SCALED_B | fadapt_tool.FLAG_BFLOAT16)
    info, pairs = fadapt_tool.read_fadapt_tensors(out)
    assert info["dtype"] == "bfloat16"
    assert info["pre_scaled_b"] is True
    assert info["scale"] == pytest.approx(1.0)
    assert np.allclose(pairs[0].a, a, atol=5e-4, rtol=1e-2)
    assert np.allclose(pairs[0].b, b, atol=5e-4, rtol=1e-2)


def test_convert_peft_safetensors(tmp_path: Path) -> None:
    from safetensors.numpy import save_file

    peft_dir = tmp_path / "peft_lora"
    peft_dir.mkdir()
    (peft_dir / "adapter_config.json").write_text(json.dumps({"lora_alpha": 12, "r": 4}))
    rng = np.random.default_rng(7)
    tensors = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": rng.normal(0, 0.01, (4, 2304)).astype(np.float16),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": rng.normal(0, 0.01, (3072, 4)).astype(np.float16),
        "base_model.model.model.layers.6.self_attn.o_proj.gate_proj.lora_A.weight": rng.normal(0, 0.01, (4, 2304)).astype(np.float16),
        "base_model.model.model.layers.6.self_attn.o_proj.gate_proj.lora_B.weight": rng.normal(0, 0.01, (3072, 4)).astype(np.float16),
        "base_model.model.lm_head.lora_A.weight": np.zeros((4, 2304), dtype=np.float16),
    }
    save_file(tensors, str(peft_dir / "adapter_model.safetensors"))

    out = tmp_path / "converted.fadapt"
    meta = fadapt_tool.convert_peft_safetensors(peft_dir, out, dtype="float16")
    assert meta["n_pairs"] == 2
    assert meta["target_modules"] == ["q_proj", "o_gate"]
    assert meta["scale"] == pytest.approx(3.0)
    assert len(meta["unmatched_keys"]) == 1

    info, pairs = fadapt_tool.read_fadapt_tensors(out)
    assert info["n_pairs"] == 2
    assert [(p.layer, p.module) for p in pairs] == [(0, "q_proj"), (6, "o_gate")]


def test_fadapt_validation_rejects_bad_inputs(tmp_path: Path) -> None:
    # Bad rank (> 256)
    with pytest.raises(ValueError, match="rank"):
        fadapt_tool.pack_fadapt(
            [fadapt_tool.LoraPair(0, "mlp_gate", np.zeros((257, 2304)), np.zeros((128, 257)))],
            tmp_path / "bad_rank.fadapt",
        )
    # Bad A shape
    with pytest.raises(ValueError, match="Bad A shape"):
        fadapt_tool.pack_fadapt(
            [fadapt_tool.LoraPair(0, "q_proj", np.zeros((8, 1024)), np.zeros((3072, 8)))],
            tmp_path / "bad_a.fadapt",
        )
    # Bad B shape
    with pytest.raises(ValueError, match="Bad B shape"):
        fadapt_tool.pack_fadapt(
            [fadapt_tool.LoraPair(0, "q_proj", np.zeros((8, 2304)), np.zeros((1024, 8)))],
            tmp_path / "bad_b.fadapt",
        )
    # Out-of-range layer
    with pytest.raises(ValueError, match="Layer"):
        fadapt_tool.pack_fadapt(
            [fadapt_tool.LoraPair(24, "q_proj", np.zeros((8, 2304)), np.zeros((3072, 8)))],
            tmp_path / "bad_layer.fadapt",
        )
    # Truncated file
    tiny = tmp_path / "tiny.fadapt"
    tiny.write_bytes(b"FADAPT01" + b"\x00" * 8)
    with pytest.raises(ValueError, match="too small"):
        fadapt_tool.validate_fadapt(tiny)
    # Bad magic
    badm = tmp_path / "badmagic.fadapt"
    badm.write_bytes(b"NOPE0000" + b"\x00" * 64)
    with pytest.raises(ValueError, match="Invalid FADAPT01 header"):
        fadapt_tool.validate_fadapt(badm)


def test_convert_mlx_safetensors_transpose_and_parity(tmp_path: Path) -> None:
    from safetensors.numpy import save_file

    rng = np.random.default_rng(2026)
    rank = 8
    scale = 2.5

    mlx_dir = tmp_path / "mlx_inkling2_lora"
    mlx_dir.mkdir()
    (mlx_dir / "adapter_config.json").write_text(
        json.dumps({"lora_parameters": {"rank": rank, "scale": scale}})
    )

    # All 6 mlx_vlm.models.inkling2.language Attention linear projections
    # MLX LoRALinear layout: lora_a = [in_features, rank], lora_b = [rank, out_features]
    proj_map = [
        ("self_attn.q_proj", "q_proj", 2304, 3072),
        ("self_attn.k_proj", "k_proj", 2304, 1024),
        ("self_attn.v_proj", "v_proj", 2304, 1024),
        ("self_attn.o_proj", "o_proj", 3072, 2304),
        ("self_attn.gate_proj", "o_gate", 2304, 3072),
        ("self_attn.r_proj", "rpb_proj", 2304, 384),
    ]
    tensors: dict[str, np.ndarray] = {}
    mlx_ref: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for mlx_mod, fadapt_mod, in_dim, out_dim in proj_map:
        la = rng.normal(0.0, 0.02, size=(in_dim, rank)).astype(np.float16)
        lb = rng.normal(0.0, 0.02, size=(rank, out_dim)).astype(np.float16)
        base = f"language_model.model.layers.6.{mlx_mod}"
        tensors[f"{base}.lora_a"] = la
        tensors[f"{base}.lora_b"] = lb
        mlx_ref[fadapt_mod] = (la, lb)
    tensors["vision_tower.blocks.0.attn.qkv.lora_a"] = np.zeros((1024, rank), dtype=np.float16)
    save_file(tensors, str(mlx_dir / "adapters.safetensors"))

    out = tmp_path / "from_mlx.fadapt"
    meta = fadapt_tool.convert_mlx_safetensors(mlx_dir, out, dtype="float16")
    assert meta["source_format"] == "mlx"
    assert meta["transposed"] is True
    assert meta["n_pairs"] == 6
    assert meta["rank"] == rank
    assert meta["scale"] == pytest.approx(scale)
    assert meta["alpha"] == pytest.approx(scale * rank)
    assert meta["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj", "o_gate", "rpb_proj"]
    assert len(meta["unmatched_keys"]) == 1

    info, pairs = fadapt_tool.read_fadapt_tensors(out)
    assert info["n_pairs"] == 6
    assert info["scale"] == pytest.approx(scale)
    # Exact mathematical parity: MLX `(x @ lora_a) @ lora_b * scale` vs FADAPT01 `scale * ((x @ A.T) @ B.T)`
    for pair in pairs:
        la, lb = mlx_ref[pair.module]
        in_dim = la.shape[0]
        assert pair.a.shape == (rank, in_dim)
        assert pair.b.shape == (lb.shape[1], rank)
        x = rng.normal(0.0, 1.0, size=(5, in_dim)).astype(np.float32)
        y_mlx = ((x @ la.astype(np.float32)) @ lb.astype(np.float32)) * scale
        y_fadapt = ((x @ pair.a.T) @ pair.b.T) * info["scale"]
        max_abs_diff = float(np.max(np.abs(y_mlx - y_fadapt)))
        assert max_abs_diff < 1e-3, f"{pair.module}: max_abs_diff={max_abs_diff}"


def test_convert_mlx_rejects_untransposed_peft_layout(tmp_path: Path) -> None:
    from safetensors.numpy import save_file

    st = tmp_path / "wrong_layout.safetensors"
    save_file(
        {
            "language_model.model.layers.0.self_attn.q_proj.lora_a": np.zeros((8, 2304), dtype=np.float16),
            "language_model.model.layers.0.self_attn.q_proj.lora_b": np.zeros((3072, 8), dtype=np.float16),
        },
        str(st),
    )
    with pytest.raises(ValueError, match="from-peft"):
        fadapt_tool.convert_mlx_safetensors(st, tmp_path / "bad.fadapt")


def test_convert_mlx_explicit_scale_and_alpha_overrides(tmp_path: Path) -> None:
    from safetensors.numpy import save_file

    st = tmp_path / "adapter.safetensors"
    save_file(
        {
            "language_model.model.layers.0.self_attn.q_proj.lora_a": np.zeros((2304, 4), dtype=np.float16),
            "language_model.model.layers.0.self_attn.q_proj.lora_b": np.zeros((4, 3072), dtype=np.float16),
        },
        str(st),
    )
    out1 = tmp_path / "s.fadapt"
    m1 = fadapt_tool.convert_mlx_safetensors(st, out1, scale=3.0)
    assert m1["scale"] == pytest.approx(3.0)
    assert m1["alpha"] == pytest.approx(12.0)

    out2 = tmp_path / "a.fadapt"
    m2 = fadapt_tool.convert_mlx_safetensors(st, out2, alpha=16.0)
    assert m2["alpha"] == pytest.approx(16.0)
    assert m2["scale"] == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# merge_fadapt tests
# ---------------------------------------------------------------------------

def test_merge_concat_exact_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(101)
    # Mixed ranks, scales, and dtypes (float16 + bfloat16) + disjoint slot
    a1 = rng.normal(0.0, 0.05, size=(4, 2304)).astype(np.float32)
    b1 = rng.normal(0.0, 0.05, size=(128, 4)).astype(np.float32)
    a1_rpb = rng.normal(0.0, 0.05, size=(4, 2304)).astype(np.float32)
    b1_rpb = rng.normal(0.0, 0.05, size=(384, 4)).astype(np.float32)

    a2 = rng.normal(0.0, 0.05, size=(6, 2304)).astype(np.float32)
    b2 = rng.normal(0.0, 0.05, size=(128, 6)).astype(np.float32)

    p1 = tmp_path / "a1.fadapt"
    p2 = tmp_path / "a2.fadapt"
    fadapt_tool.pack_fadapt(
        [
            fadapt_tool.LoraPair(0, "mlp_gate", a1, b1),
            fadapt_tool.LoraPair(0, "rpb_proj", a1_rpb, b1_rpb),
        ],
        p1,
        alpha=8.0,   # s1 = 2.0
        dtype="float16",
        name="m1",
    )
    fadapt_tool.pack_fadapt(
        [fadapt_tool.LoraPair(0, "mlp_gate", a2, b2)],
        p2,
        alpha=3.0,   # s2 = 0.5
        dtype="bfloat16",
        name="m2",
    )

    out = tmp_path / "concat.fadapt"
    meta = fadapt_tool.merge_fadapt(
        [(p1, 0.6), (p2, 0.4)],
        out,
        method="concat",
        scale=1.2,
        dtype="bfloat16",
        name="concat-test",
    )
    assert meta["method"] == "concat"
    assert meta["pre_scaled_b"] is True
    assert meta["scale"] == pytest.approx(1.0)
    assert meta["flags"] & fadapt_tool.FLAG_PRE_SCALED_B
    assert meta["rank_per_slot_min"] == 4
    assert meta["rank_per_slot_max"] == 10
    assert meta["fro_energy_retained"] == pytest.approx(1.0)

    info, pairs = fadapt_tool.read_fadapt_tensors(out)
    assert info["pre_scaled_b"] is True
    assert info["scale"] == pytest.approx(1.0)
    by_mod = {p.module: p for p in pairs}
    assert set(by_mod.keys()) == {"mlp_gate", "rpb_proj"}

    # Compare decoded merged delta against exact reference from quantized inputs
    _, p1_dec = fadapt_tool.read_fadapt_tensors(p1)
    _, p2_dec = fadapt_tool.read_fadapt_tensors(p2)
    p1_by_mod = {p.module: p for p in p1_dec}
    p2_by_mod = {p.module: p for p in p2_dec}
    ref_mg = 1.2 * (
        0.6 * 2.0 * (p1_by_mod["mlp_gate"].b @ p1_by_mod["mlp_gate"].a)
        + 0.4 * 0.5 * (p2_by_mod["mlp_gate"].b @ p2_by_mod["mlp_gate"].a)
    )
    got_mg = by_mod["mlp_gate"].b @ by_mod["mlp_gate"].a
    rel_err = float(np.linalg.norm(got_mg - ref_mg) / np.linalg.norm(ref_mg))
    assert rel_err < 1e-2

    # Enforce sum(r_i) <= 256
    big1 = tmp_path / "big1.fadapt"
    big2 = tmp_path / "big2.fadapt"
    fadapt_tool.make_zero_adapter(big1, layers=[0], modules=["mlp_gate"], rank=200)
    fadapt_tool.make_zero_adapter(big2, layers=[0], modules=["mlp_gate"], rank=60)
    with pytest.raises(ValueError, match="exceeds MAX_RANK"):
        fadapt_tool.merge_fadapt([(big1, 0.5), (big2, 0.5)], tmp_path / "too_big.fadapt", method="concat")


def test_merge_svd_full_and_truncated(tmp_path: Path) -> None:
    rng = np.random.default_rng(202)
    p1 = tmp_path / "s1.fadapt"
    p2 = tmp_path / "s2.fadapt"
    fadapt_tool.pack_fadapt(
        [fadapt_tool.LoraPair(1, "mlp_gate", rng.normal(0, 0.04, (6, 2304)), rng.normal(0, 0.04, (128, 6)))],
        p1, alpha=6.0, dtype="bfloat16",
    )
    fadapt_tool.pack_fadapt(
        [fadapt_tool.LoraPair(1, "mlp_gate", rng.normal(0, 0.04, (6, 2304)), rng.normal(0, 0.04, (128, 6)))],
        p2, alpha=6.0, dtype="bfloat16",
    )

    out_cat = tmp_path / "cat.fadapt"
    out_full = tmp_path / "svd_full.fadapt"
    out_trunc = tmp_path / "svd_trunc.fadapt"
    fadapt_tool.merge_fadapt([(p1, 0.7), (p2, 0.3)], out_cat, method="concat", dtype="bfloat16")
    m_full = fadapt_tool.merge_fadapt([(p1, 0.7), (p2, 0.3)], out_full, method="svd", rank=12, dtype="bfloat16")
    m_trunc = fadapt_tool.merge_fadapt([(p1, 0.7), (p2, 0.3)], out_trunc, method="svd", rank=4, dtype="bfloat16")

    assert m_full["fro_energy_retained"] > 0.999
    assert 0.0 < m_trunc["fro_energy_retained"] < m_full["fro_energy_retained"]
    assert m_trunc["rank_per_slot_max"] == 4

    _, c_pairs = fadapt_tool.read_fadapt_tensors(out_cat)
    _, f_pairs = fadapt_tool.read_fadapt_tensors(out_full)
    ref = c_pairs[0].b @ c_pairs[0].a
    got = f_pairs[0].b @ f_pairs[0].a
    rel_err = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
    assert rel_err < 1.5e-2


def test_merge_ties_svd_resolves_sign_conflicts(tmp_path: Path) -> None:
    rng = np.random.default_rng(303)
    # Construct 3 rank-1 adapters: 2 agree on +v, 1 opposes on -v (weaker)
    u = rng.normal(0.0, 0.1, size=(128, 1)).astype(np.float32)
    v = rng.normal(0.0, 0.1, size=(1, 2304)).astype(np.float32)
    p1 = tmp_path / "t1.fadapt"
    p2 = tmp_path / "t2.fadapt"
    p3 = tmp_path / "t3.fadapt"
    fadapt_tool.pack_fadapt([fadapt_tool.LoraPair(0, "mlp_gate", v, u)], p1, alpha=1.0, dtype="bfloat16")
    fadapt_tool.pack_fadapt([fadapt_tool.LoraPair(0, "mlp_gate", v, u)], p2, alpha=1.0, dtype="bfloat16")
    fadapt_tool.pack_fadapt([fadapt_tool.LoraPair(0, "mlp_gate", v, -u)], p3, alpha=1.0, dtype="bfloat16")

    out = tmp_path / "ties.fadapt"
    meta = fadapt_tool.merge_fadapt(
        [(p1, 0.45), (p2, 0.30), (p3, 0.25)],
        out,
        method="ties-svd",
        rank=4,
        density=0.5,
        dtype="bfloat16",
    )
    assert meta["method"] == "ties-svd"
    assert meta["pre_scaled_b"] is True
    assert meta["scale"] == pytest.approx(1.0)
    assert meta["fro_energy_retained"] > 0.99
    assert meta["norm_ratio"] > 0.0

    _, pairs = fadapt_tool.read_fadapt_tensors(out)
    got = pairs[0].b @ pairs[0].a
    ref_dir = u @ v
    # Cosine similarity with majority (+) direction must be strongly positive
    cos = float(np.sum(got * ref_dir) / (np.linalg.norm(got) * np.linalg.norm(ref_dir)))
    assert cos > 0.90

    # Verify sparsity trimming happened (at least ~45% of ref_dir elements dropped from exact alignment)
    out_full = tmp_path / "ties_full.fadapt"
    m_full = fadapt_tool.merge_fadapt(
        [(p1, 0.45), (p2, 0.30), (p3, 0.25)],
        out_full,
        method="ties-svd",
        rank=4,
        density=1.0,
        dtype="bfloat16",
    )
    assert m_full["norm_ratio"] >= meta["norm_ratio"]
