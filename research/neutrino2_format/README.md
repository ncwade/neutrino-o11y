# Neutrino-2 Format Interoperability Research

CPU-only format documentation and tooling for Fermion Neutrino-2 weights and LoRA adapters (personal/research interoperability under Fermion Community License 1.1 §3.2).

## Files

- [fv51_spec.md](fv51_spec.md) — `FV51MAC1`, `FERMV510`, `FEAG3M01`, and `FERMSPC1` container layouts, tensor tables, quantization block formats (`NF4 g128`, 5-bit `g64`, `v51_hyb_l16_tb` 1.0–2.0 bpw MoE lattice VQ), `r51` rotation metadata, and TRTC v4 / `FV5`/`FV5B` comparison.
- [fadapt_spec.md](fadapt_spec.md) — Complete `FADAPT01` (`.fadapt`) binary specification derived from `libfermion_n2.dylib`: 32-byte header, flags, JSON manifest schema, 8 supported modules & shapes, loop-layer semantics, Metal kernels, and all error codes (`-1` to `-15`).
- [inspect_fv51.py](inspect_fv51.py) — CLI inspector for local files, HTTP Range URLs, or saved JSON headers (`FV51MAC1`, `FERMV510`, `FEAG3M01`, `FERMSPC1`, `FADAPT01`).
- [fadapt_tool.py](fadapt_tool.py) — Complete `FADAPT01` packer, validator, zero/identity adapter generator, and PEFT (`adapter_model.safetensors`) → `.fadapt` converter.
- `headers/*.json` — Saved public JSON container headers fetched via small HTTP Range requests for offline testing.

## Quick Usage

```bash
# Inspect saved or remote container header (CPU-only, ~124 KB download)
.venv/bin/python research/neutrino2_format/inspect_fv51.py research/neutrino2_format/headers/mac_header.json
.venv/bin/python research/neutrino2_format/inspect_fv51.py https://huggingface.co/FermionResearch/Neutrino-2/resolve/main/neutrino-2-mac.weights

# Create a zero-delta identity adapter & validate it
.venv/bin/python research/neutrino2_format/fadapt_tool.py make-zero /tmp/zero.fadapt --layers 0,6 --modules q_proj,k_proj,v_proj,o_proj --rank 8
.venv/bin/python research/neutrino2_format/fadapt_tool.py inspect /tmp/zero.fadapt

# Convert a HuggingFace PEFT safetensors adapter to .fadapt
.venv/bin/python research/neutrino2_format/fadapt_tool.py from-peft ./my_peft_adapter ./my_adapter.fadapt --dtype float16

# Convert an mlx_vlm Inkling-2 LoRA adapter (auto-transposes lora_a/lora_b) to .fadapt
.venv/bin/python research/neutrino2_format/fadapt_tool.py from-mlx ./my_mlx_adapter/adapters.safetensors ./my_adapter.fadapt --alpha 16 --dtype float16

# Run CPU unit tests
.venv/bin/pytest tests/test_format_re.py -v
```

## Runtime Verification Status

**VERIFIED END-TO-END** on Apple M3 Pro (36 GB) against cached `~/.fermion/models/neutrino-2-mac.weights` (`FV51MAC1`, `4,841,920,896` B) and `neutrino-2-draft-mac-v4.weights` (`FEAG3M01`, `137,539,456` B):
- `zero_fp16.fadapt` (all 8 modules × layers `0, 6, 17, 23` = 32 pairs, `r=8`, `alpha=16`, `scale=2.0`, `float16`): loaded via `fv51_load_adapter` (`rc=0`), **bit-exact parity** (`max_abs_diff = 0.000000e+00`).
- `zero_bf16.fadapt` (`bfloat16`, `pre_scaled_b=True`, `scale=1.0`, layers `6, 12`, `q_proj,o_proj` = 4 pairs): loaded (`rc=0`), **bit-exact parity** (`max_abs_diff = 0.000000e+00`).
- `nonzero_fp16.fadapt` (`L00.q_proj`, `r=8`, `alpha=16`, random `N(0, 0.05)`): loaded (`rc=0`), perturbed logits (`max_abs_diff = 0.9262`).
- `unload_adapter()`: restored `has_adapter() == False` and exact baseline parity (`max_abs_diff = 0.000000e+00`).
