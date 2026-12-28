"""Memory-safe MLX LoRA trainer for Apache-2.0 Inkling-2-Mini (text-only).

Produces standard MLX LoRA safetensors compatible with
`research/neutrino2_format/fadapt_tool.py from-mlx` -> portable `.fadapt`
adapter for native 4.84 GB `Neutrino-2` serving.

CRITICAL LICENSE RULE (Fermion Community License 1.1 §4.1):
Train ONLY on 100% clean synthetic/procedural observability trajectories.
Never feed Neutrino-2 outputs into Inkling-2-Mini training.

Technical notes:
- `mlx_vlm.models.inkling2.language` already disables its `short_convolution`,
  `prepare_attention_heads`, and `grouped_expert_projections` Metal kernels when
  `self.training` is True.
- The ONLY Metal kernel still called during training is `banded_additive_mask`
  (imported from `mlx_vlm.models.inkling.language`), which raises:
  `ValueError: [Primitive::vjp] Not implemented for CustomKernel.`
- `patch_inkling2_for_training()` replaces `banded_additive_mask` inside the
  `inkling2.language` module namespace ONLY for the duration of training with
  `banded_additive_mask_differentiable()`, matching the Metal kernel's FP32
  accumulation with exact backward gradients.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Iterator

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten

DEFAULT_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj")
ALL_FADAPT_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "r_proj",
    "mlp_gate",
    "mlp_resid",
)
FADAPT_COMPATIBLE_MODULES = frozenset(ALL_FADAPT_MODULES)
ATTN_LORA_MODULES = frozenset({"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "r_proj"})


class LoRAProjectionDelta(nn.Module):
    """Standalone low-rank delta `scale * ((x @ lora_a) @ lora_b)` matching MLX LoRALinear layout.

    - `lora_a`: `[in_dims, r]`
    - `lora_b`: `[r, out_dims]` (zero-initialized so initial delta is identically 0)
    """

    def __init__(
        self,
        in_dims: int,
        out_dims: int,
        r: int = 8,
        scale: float = 2.0,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> None:
        super().__init__()
        self.scale = float(scale)
        init_scale = 1.0 / math.sqrt(in_dims)
        self.lora_a = mx.random.uniform(low=-init_scale, high=init_scale, shape=(in_dims, r)).astype(dtype)
        self.lora_b = mx.zeros((r, out_dims), dtype=dtype)

    def __call__(self, x: mx.array) -> mx.array:
        return (self.scale * ((x.astype(self.lora_a.dtype) @ self.lora_a) @ self.lora_b)).astype(x.dtype)


def _route_with_lora(
    x: mx.array,
    weight: mx.array,
    bias: mx.array,
    top_k: int,
    route_scale: float,
    gate_lora: LoRAProjectionDelta | None,
) -> tuple[mx.array, mx.array]:
    """Exact Inkling2 `_route()` with optional pre-sigmoid `mlp_gate` LoRA logit delta (#130)."""
    logits = x.astype(mx.float32) @ weight.astype(mx.float32).T
    if gate_lora is not None:
        logits = logits + gate_lora(x).astype(mx.float32)
    scores = mx.sigmoid(logits)
    indices = mx.argpartition(-(scores + bias), top_k - 1, axis=-1)[..., :top_k]
    indices = mx.stop_gradient(indices)
    weights = mx.take_along_axis(scores, indices, axis=-1)
    weights = weights / (weights.sum(axis=-1, keepdims=True) + 1e-20) * route_scale
    return indices, weights


def _attach_mlp_hook_patches() -> None:
    """Wrap SparseMoE.__call__ and DecoderLayer.__call__ once to honor optional `gate_lora`/`mlp_resid_lora`.

    Verified exact math against `libfermion_n2.dylib` (#130):
    - `mlp_gate` (`2304 -> 128`): added to router logits from `x_post_attn_norm` BEFORE sigmoid & top-k.
    - `mlp_resid` (`2304 -> 2304`): added to `self.mlp(x_post_attn_norm)` IMMEDIATELY BEFORE `self.mlp_sconv(...)`.
    """
    from mlx_vlm.models.inkling2 import language as ink2_lang

    if getattr(ink2_lang.SparseMoE, "_fadapt_patched", False):
        return

    orig_moe_call = ink2_lang.SparseMoE.__call__

    def _moe_call(self, x, speculative_verify=False):
        gate_lora = self.get("gate_lora")
        if gate_lora is None:
            return orig_moe_call(self, x, speculative_verify=speculative_verify)
        indices, weights = _route_with_lora(
            x,
            self.gate_weight,
            self.e_score_correction_bias,
            self.top_k,
            self.route_scale,
            gate_lora,
        )
        out = self.switch_mlp(x, indices)
        return ink2_lang._combine_routes(out, weights)

    ink2_lang.SparseMoE.__call__ = _moe_call
    ink2_lang.SparseMoE._fadapt_patched = True

    orig_layer_call = ink2_lang.DecoderLayer.__call__

    def _layer_call(self, x, blocks, cache=None, messages=None, speculative_verify=False):
        resid_lora = self.get("mlp_resid_lora")
        if resid_lora is None:
            return orig_layer_call(self, x, blocks, cache=cache, messages=messages, speculative_verify=speculative_verify)
        conv = cache[1] if cache is not None else None
        mask = ink2_lang._cache_padding_mask(conv, x.shape[1])
        mixed = self.attention_input(blocks, x) if self.attention_input is not None else x[..., None, :]
        if self.is_sliding and messages is None:
            attn = self.self_attn(self.input_layernorm(mixed[..., 0, :]).astype(x.dtype), cache=cache, conv_mask=mask)
        else:
            parts = [mixed[..., min(i, mixed.shape[-2] - 1), :] for i in range(3)]
            if messages is not None:
                parts = [
                    self.controllers[name](part, messages[..., i, :])
                    for i, (name, part) in enumerate(zip(("attn", "k", "v"), parts))
                ]
            norms = (
                (self.input_layernorm,) * 3
                if self.is_sliding
                else (self.q_input_layernorm, self.k_input_layernorm, self.v_input_layernorm)
            )
            parts = [norm(part).astype(x.dtype) for norm, part in zip(norms, parts)]
            attn = self.self_attn(*parts, cache=cache, conv_mask=mask)
        residual = self.attn_sconv(
            attn,
            conv,
            mask,
            residual=None if self.is_block_boundary else x,
            output_dtype=mx.float32,
        )
        if self.is_block_boundary:
            blocks.append(x)
        hidden = self.mlp_input(blocks, residual)[..., 0, :]
        if messages is not None:
            hidden = self.controllers["mlp"](hidden, messages[..., 3, :])
        x_post_attn_norm = self.post_attention_layernorm(hidden).astype(x.dtype)
        mlp_out = self.mlp(x_post_attn_norm, speculative_verify=speculative_verify)
        # Exact placement (#130): add mlp_resid delta immediately BEFORE self.mlp_sconv(...)
        mlp_out = mlp_out + resid_lora(x_post_attn_norm).astype(mlp_out.dtype)
        out = self.mlp_sconv(mlp_out, conv, mask, residual=residual, output_dtype=x.dtype)
        if conv is not None:
            conv.advance(x.shape[1])
        return out

    ink2_lang.DecoderLayer.__call__ = _layer_call
    ink2_lang.DecoderLayer._fadapt_patched = True


def banded_additive_mask_differentiable(
    rel: mx.array,
    proj: mx.array,
    q_offset: int,
    S: int,
    sliding: int,
    rel_extent: int,
    left_padding: mx.array | None = None,
    shape_ref: mx.array | None = None,
) -> mx.array:
    """Pure-MLX differentiable replacement for Inkling's Metal `_mask_kernel`.

    Matches `mlx_vlm/models/inkling/language.py::_MASK_V2_SRC` FP32 dot product
    and masking semantics while supporting full autograd VJP through `rel` and `proj`.
    """
    B, LQ, H, _ = rel.shape
    dtype = rel.dtype
    q_offset = int(q_offset)
    S = int(S)
    sliding = int(sliding)
    rel_extent = int(rel_extent)

    rl = (rel.astype(mx.float32) @ proj.astype(mx.float32)).transpose(0, 2, 1, 3)
    qp = mx.arange(LQ) + q_offset
    kp = mx.arange(S)
    dist = qp[:, None] - kp[None, :]
    gidx = mx.broadcast_to(
        mx.clip(dist, 0, rel_extent - 1)[None, None], (B, H, LQ, S)
    )
    pb = mx.take_along_axis(rl, gidx, axis=-1)
    pb = mx.where((dist >= rel_extent)[None, None], mx.array(0.0, mx.float32), pb)
    masked = dist < 0
    if sliding > 0:
        masked = masked | (dist >= sliding)
    neg_inf = mx.array(-1e30, dtype)
    mask = mx.where(masked[None, None], neg_inf, pb.astype(dtype))

    if left_padding is not None:
        valid = mx.arange(S)[None, :] >= left_padding[:, None]
        mask = mx.where(valid[:, None, None, :], mask, neg_inf)
    return mask.astype(dtype)


_ORIG_BANDED_MASK: Any = None


@contextlib.contextmanager
def patch_inkling2_for_training() -> Iterator[None]:
    """Temporarily replace Inkling2's non-differentiable banded mask kernel."""
    global _ORIG_BANDED_MASK
    from mlx_vlm.models.inkling2 import language as ink2_lang

    orig_mask = ink2_lang.banded_additive_mask
    if _ORIG_BANDED_MASK is None:
        _ORIG_BANDED_MASK = orig_mask
    ink2_lang.banded_additive_mask = banded_additive_mask_differentiable
    try:
        yield
    finally:
        ink2_lang.banded_additive_mask = orig_mask


def attach_fadapt_lora(
    lm: nn.Module,
    layer_ids: list[int] | None = None,
    target_modules: tuple[str, ...] = DEFAULT_TARGET_MODULES,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    lora_dtype: mx.Dtype = mx.bfloat16,
    seed: int = 42,
) -> dict[str, Any]:
    """Freeze base model and attach MLX LoRALinear adapters to FADAPT01-compatible projections."""
    from mlx_vlm.trainer.peft.lora_layers import LoRALinear

    for m in target_modules:
        if m not in FADAPT_COMPATIBLE_MODULES:
            raise ValueError(f"Module {m!r} is not FADAPT01-compatible (allowed: {sorted(FADAPT_COMPATIBLE_MODULES)})")

    mx.random.seed(seed)
    lm.freeze()
    scale = float(alpha) / float(rank)
    num_layers = len(lm.model.layers)
    selected = list(range(num_layers)) if layer_ids is None else list(layer_ids)

    use_mlp_hooks = any(m in ("mlp_gate", "mlp_resid") for m in target_modules)
    if use_mlp_hooks:
        _attach_mlp_hook_patches()

    attached = 0
    for idx in selected:
        layer = lm.model.layers[idx]
        for mod_name in target_modules:
            if mod_name in ATTN_LORA_MODULES:
                base_lin = getattr(layer.self_attn, mod_name, None)
                if base_lin is None:
                    continue
                lora_lin = LoRALinear.from_base(base_lin, r=rank, dropout=dropout, scale=scale)
                lora_lin.lora_a = lora_lin.lora_a.astype(lora_dtype)
                lora_lin.lora_b = lora_lin.lora_b.astype(lora_dtype)
                setattr(layer.self_attn, mod_name, lora_lin)
                attached += 1
            elif mod_name == "mlp_gate":
                n_experts, h_dim = layer.mlp.gate_weight.shape
                layer.mlp.gate_lora = LoRAProjectionDelta(h_dim, n_experts, r=rank, scale=scale, dtype=lora_dtype)
                attached += 1
            elif mod_name == "mlp_resid":
                h_dim = layer.mlp.gate_weight.shape[1]
                layer.mlp_resid_lora = LoRAProjectionDelta(h_dim, h_dim, r=rank, scale=scale, dtype=lora_dtype)
                attached += 1

    trainable = tree_flatten(lm.trainable_parameters())
    trainable_params = sum(p.size for _, p in trainable)
    return {
        "layers": selected,
        "target_modules": list(target_modules),
        "rank": rank,
        "alpha": float(alpha),
        "scale": scale,
        "attached_pairs": attached,
        "trainable_tensors": len(trainable),
        "trainable_params": int(trainable_params),
        "lora_dtype": str(lora_dtype),
    }


def _run_layer_maybe_checkpointed(
    layer_mod: nn.Module,
    x: mx.array,
    messages: mx.array | None,
    blocks: list[mx.array],
    use_checkpoint: bool,
) -> mx.array:
    """Call `layer_mod` with gradient checkpointing that preserves ALL trainable param grads.

    Note: plain `mx.checkpoint(lambda ...: layer_mod(...))` drops gradients to
    parameters captured via closure in MLX! Passing `layer_mod.trainable_parameters()`
    explicitly as tensor arguments fixes gradient tracking 100%.
    """
    if not use_checkpoint:
        return layer_mod(x, blocks, cache=None, messages=messages, speculative_verify=False)

    flat_params = tree_flatten(layer_mod.trainable_parameters())
    if not flat_params:
        def _ck_no_param(x_arg, msg_arg, *blks_arg):
            return layer_mod(x_arg, list(blks_arg), cache=None, messages=msg_arg, speculative_verify=False)
        return mx.checkpoint(_ck_no_param)(x, messages, *blocks)

    keys = [k for k, _ in flat_params]
    vals = [v for _, v in flat_params]
    n_p = len(vals)

    def _ck_with_params(x_arg, msg_arg, *rest):
        p_vals = rest[:n_p]
        blks_arg = list(rest[n_p:])
        orig_update = layer_mod.trainable_parameters()
        layer_mod.update(tree_unflatten(list(zip(keys, p_vals))))
        try:
            return layer_mod(x_arg, blks_arg, cache=None, messages=msg_arg, speculative_verify=False)
        finally:
            layer_mod.update(orig_update)

    return mx.checkpoint(_ck_with_params)(x, messages, *vals, *blocks)


def forward_language_model_checkpointed(
    lm: nn.Module,
    input_ids: mx.array,
    use_checkpoint: bool = True,
) -> mx.array:
    """Memory-safe forward pass for Inkling2 LanguageModel with optional per-visit mx.checkpoint.

    Avoids retaining activations for all 48 looped layer visits simultaneously on 36 GB M3 Pro.
    """
    tm = lm.model
    x = tm.embed(input_ids)
    blocks: list[mx.array] = []
    bank: mx.array | None = None
    prelude: mx.array | None = None
    prelude_blocks: list[mx.array] = []

    first_trainable_layer = min(
        (i for i, lyr in enumerate(tm.layers) if tree_flatten(lyr.trainable_parameters())),
        default=len(tm.layers),
    )
    for visit, index in enumerate(tm.layer_indices):
        if tm.loop is not None and index == tm.loop.core_start:
            if visit == index:
                prelude, prelude_blocks = x, blocks.copy()
            else:
                states = mx.stack([*blocks[len(prelude_blocks) + 1 :], x], axis=-2)
                bank = mx.fast.rms_norm(states.astype(mx.float32), None, 1e-6)
                x, blocks = prelude, prelude_blocks.copy()

        # Cut autograd tape before the first trainable layer so frozen prelude/looped
        # visits allocate ZERO backward activations (massive speedup & RAM savings!).
        if index < first_trainable_layer:
            x = mx.stop_gradient(x)
            layer_ck = False
        else:
            layer_ck = use_checkpoint

        messages = None
        if bank is not None and index < tm.loop.core_end:
            query = tm.message_queries[index - tm.loop.core_start]
            scores = (query @ bank.swapaxes(-1, -2)) * x.shape[-1] ** -0.5
            messages = mx.softmax(scores, axis=-1) @ bank

        layer_mod = tm.layers[index]
        if layer_ck and layer_mod.is_block_boundary:
            prev_x = x
            x = _run_layer_maybe_checkpointed(layer_mod, x, messages, blocks, True)
            blocks.append(prev_x)
        else:
            x = _run_layer_maybe_checkpointed(layer_mod, x, messages, blocks, layer_ck)
        if index < first_trainable_layer and layer_mod.is_block_boundary:
            blocks[-1] = mx.stop_gradient(blocks[-1])

    h = tm.final_input(blocks, x)[..., 0, :]
    normed = tm.norm(h)
    return lm._logits_from_norm(normed)


def _forward_hidden_before_logits(
    lm: nn.Module,
    input_ids: mx.array,
    use_checkpoint: bool = True,
) -> mx.array:
    """Run looped Inkling2 transformer stack and return pre-norm hidden states."""
    tm = lm.model
    x = tm.embed(input_ids)
    blocks: list[mx.array] = []
    bank: mx.array | None = None
    prelude: mx.array | None = None
    prelude_blocks: list[mx.array] = []

    first_trainable_layer = min(
        (i for i, lyr in enumerate(tm.layers) if tree_flatten(lyr.trainable_parameters())),
        default=len(tm.layers),
    )
    for visit, index in enumerate(tm.layer_indices):
        if tm.loop is not None and index == tm.loop.core_start:
            if visit == index:
                prelude, prelude_blocks = x, blocks.copy()
            else:
                states = mx.stack([*blocks[len(prelude_blocks) + 1 :], x], axis=-2)
                bank = mx.fast.rms_norm(states.astype(mx.float32), None, 1e-6)
                x, blocks = prelude, prelude_blocks.copy()

        # Cut autograd tape before the first trainable layer so frozen prelude/looped
        # visits allocate ZERO backward activations (massive speedup & RAM savings!).
        if index < first_trainable_layer:
            x = mx.stop_gradient(x)
            layer_ck = False
        else:
            layer_ck = use_checkpoint

        messages = None
        if bank is not None and index < tm.loop.core_end:
            query = tm.message_queries[index - tm.loop.core_start]
            scores = (query @ bank.swapaxes(-1, -2)) * x.shape[-1] ** -0.5
            messages = mx.softmax(scores, axis=-1) @ bank

        layer_mod = tm.layers[index]
        if layer_ck and layer_mod.is_block_boundary:
            prev_x = x
            x = _run_layer_maybe_checkpointed(layer_mod, x, messages, blocks, True)
            blocks.append(prev_x)
        else:
            x = _run_layer_maybe_checkpointed(layer_mod, x, messages, blocks, layer_ck)
        if index < first_trainable_layer and layer_mod.is_block_boundary:
            blocks[-1] = mx.stop_gradient(blocks[-1])

    return tm.final_input(blocks, x)[..., 0, :]


def chunked_masked_ce_loss(
    lm: nn.Module,
    input_ids: mx.array,
    target_start: int,
    use_checkpoint: bool = True,
) -> tuple[mx.array, mx.array]:
    """Compute completion-only cross-entropy over target tokens `[target_start, L)`.

    Avoids materializing `[1, L, 200058]` logits over the entire prompt! Only
    projects hidden states for the supervised assistant completion slice.
    """
    h = _forward_hidden_before_logits(lm, input_ids, use_checkpoint=use_checkpoint)
    # Slice ONLY positions predicting target tokens [target_start, L) -> huge RAM savings (vocab=200k)!
    pos_start = max(0, target_start - 1)
    h_slice = h[:, pos_start:-1, :]
    targets = input_ids[:, pos_start + 1 :]
    logits = lm._logits_from_norm(lm.model.norm(h_slice))
    loss = nn.losses.cross_entropy(logits.astype(mx.float32), targets, reduction="mean")
    n_toks = mx.array(targets.size, dtype=mx.float32)
    return loss, n_toks


def sequence_target_logprob(
    lm: nn.Module,
    input_ids: mx.array,
    target_start: int,
    use_checkpoint: bool = True,
) -> tuple[mx.array, mx.array, mx.array]:
    """Compute `(sum_logp, mean_logp, n_toks)` over assistant target tokens `[target_start, L)`.

    Uses vocab-sliced logits starting at `pos_start = max(0, target_start - 1)` so
    prompt tokens never allocate `[1, L, 200058]` logit buffers.
    """
    h = _forward_hidden_before_logits(lm, input_ids, use_checkpoint=use_checkpoint)
    pos_start = max(0, target_start - 1)
    h_slice = h[:, pos_start:-1, :]
    targets = input_ids[:, pos_start + 1 :]
    if targets.size == 0:
        zero = mx.array(0.0, dtype=mx.float32)
        return zero, zero, zero
    logits = lm._logits_from_norm(lm.model.norm(h_slice)).astype(mx.float32)
    # Fused, numerically stable per-token log-prob = -cross_entropy(reduction="none")
    tok_logp = -nn.losses.cross_entropy(logits, targets, reduction="none")
    sum_logp = mx.sum(tok_logp)
    n_toks = mx.array(targets.size, dtype=mx.float32)
    mean_logp = sum_logp / n_toks
    return sum_logp, mean_logp, n_toks


def chunked_dpo_sft_loss(
    lm: nn.Module,
    chosen_ids: mx.array,
    chosen_start: int,
    rejected_ids: mx.array,
    rejected_start: int,
    ref_chosen_logp: float | mx.array,
    ref_rejected_logp: float | mx.array,
    *,
    beta: float = 1.0,
    sft_weight: float = 0.25,
    use_checkpoint: bool = True,
) -> tuple[mx.array, dict[str, mx.array]]:
    """Length-normalized DPO loss on `mean_logp` plus chosen-response SFT NLL.

    `logits_dpo = beta * ((pi_c - ref_c) - (pi_r - ref_r))`
    `loss = -log_sigmoid(logits_dpo) + sft_weight * (-pi_c)`
    """
    _, pi_c_mean, n_c = sequence_target_logprob(lm, chosen_ids, chosen_start, use_checkpoint=use_checkpoint)
    _, pi_r_mean, n_r = sequence_target_logprob(lm, rejected_ids, rejected_start, use_checkpoint=use_checkpoint)
    ref_c = ref_chosen_logp.astype(mx.float32) if isinstance(ref_chosen_logp, mx.array) else mx.array(float(ref_chosen_logp), dtype=mx.float32)
    ref_r = ref_rejected_logp.astype(mx.float32) if isinstance(ref_rejected_logp, mx.array) else mx.array(float(ref_rejected_logp), dtype=mx.float32)
    beta_arr = mx.array(float(beta), dtype=mx.float32)
    sft_w = mx.array(float(sft_weight), dtype=mx.float32)

    dpo_margin = (pi_c_mean - ref_c) - (pi_r_mean - ref_r)
    logits_dpo = beta_arr * dpo_margin
    loss_dpo = -nn.log_sigmoid(logits_dpo)
    nll_chosen = -pi_c_mean
    total_loss = loss_dpo + sft_w * nll_chosen
    metrics = {
        "loss_dpo": loss_dpo,
        "nll_chosen": nll_chosen,
        "dpo_margin": dpo_margin,
        "dpo_acc": (logits_dpo > 0).astype(mx.float32),
        "pi_c_mean": pi_c_mean,
        "pi_r_mean": pi_r_mean,
        "n_chosen_toks": n_c,
        "n_rejected_toks": n_r,
    }
    return total_loss, metrics


def _build_synthetic_model(dtype: mx.Dtype = mx.bfloat16) -> nn.Module:
    from mlx_vlm.models.inkling2.config import LoopConfig, TextConfig
    from mlx_vlm.models.inkling2.language import LanguageModel

    cfg = TextConfig(
        model_type="inkling2_loop_text",
        hidden_size=256,
        num_hidden_layers=6,
        vocab_size=1024,
        unpadded_vocab_size=1000,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=64,
        sliding_window_size=16,
        d_rel=16,
        rel_extent=32,
        intermediate_size=128,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_layers_per_attn_res_block=2,
        loop_config=LoopConfig(core_start=2, core_end=4, num_passes=3, gate_rank=16),
    )
    lm = LanguageModel(cfg)
    lm.set_dtype(dtype)
    mx.eval(lm.parameters())
    return lm


def run_synthetic_preflight() -> dict[str, Any]:
    """Verify forward parity (<1e-3 vs Metal kernel) and VJP gradient flow on tiny synthetic Inkling-2."""
    lm = _build_synthetic_model(dtype=mx.bfloat16)
    x = mx.random.randint(0, 1000, (1, 8))

    # 1. Parity: Metal kernels (eval) vs differentiable patch (train)
    lm.eval()
    logits_metal = lm(x).logits.astype(mx.float32)
    mx.eval(logits_metal)

    with patch_inkling2_for_training():
        lm.train()
        logits_diff = lm(x).logits.astype(mx.float32)
        logits_ck = forward_language_model_checkpointed(lm, x, use_checkpoint=True).astype(mx.float32)
        mx.eval(logits_diff, logits_ck)

    diff_vs_metal = float(mx.max(mx.abs(logits_metal - logits_diff)).item())
    diff_vs_ck = float(mx.max(mx.abs(logits_diff - logits_ck)).item())

    # 2. Backward VJP test with LoRA on ALL 8 FADAPT01-compatible modules
    info = attach_fadapt_lora(
        lm,
        target_modules=ALL_FADAPT_MODULES,
        rank=8,
        alpha=16.0,
        dropout=0.0,
        lora_dtype=mx.bfloat16,
    )
    # Set tiny non-zero rel_proj and lora_b so r_proj and all lora_a tensors receive gradients
    for layer in lm.model.layers:
        layer.self_attn.rel_proj = (mx.random.normal(layer.self_attn.rel_proj.shape) * 0.05).astype(mx.bfloat16)
        for mod_name in ALL_FADAPT_MODULES:
            if mod_name in ATTN_LORA_MODULES:
                lora_mod = getattr(layer.self_attn, mod_name)
            elif mod_name == "mlp_gate":
                lora_mod = layer.mlp.gate_lora
            else:
                lora_mod = layer.mlp_resid_lora
            lora_mod.lora_b = (mx.random.normal(lora_mod.lora_b.shape) * 0.01).astype(mx.bfloat16)
    mx.eval(lm.trainable_parameters())

    x_long = mx.random.randint(0, 1000, (1, 48))

    def _loss_fn(model, inp):
        loss, _ = chunked_masked_ce_loss(model, inp, target_start=24, use_checkpoint=True)
        return loss

    with patch_inkling2_for_training():
        lm.train()
        loss_val, grads = nn.value_and_grad(lm, _loss_fn)(lm, x_long)
        mx.eval(loss_val, grads)

    flat_g = tree_flatten(grads)
    nonzero_grads = sum(1 for _, g in flat_g if float(mx.max(mx.abs(g)).item()) > 0.0)
    result = {
        "status": "ok" if nonzero_grads == info["trainable_tensors"] else "failed",
        "forward_max_abs_diff_vs_metal_bf16": round(diff_vs_metal, 6),
        "checkpoint_max_abs_diff_bf16": round(diff_vs_ck, 6),
        "loss": round(float(loss_val.item()), 4),
        "trainable_tensors": info["trainable_tensors"],
        "nonzero_grad_tensors": nonzero_grads,
        "attached_pairs": info["attached_pairs"],
    }
    if nonzero_grads != info["trainable_tensors"]:
        raise RuntimeError(f"Gradient flow check failed: {result}")
    return result


def load_inkling2_text_only(model_id_or_path: str) -> tuple[nn.Module, Any, dict[str, Any]]:
    """Load Inkling-2-Mini text-only MLX checkpoint, skipping vision_tower and mtp weights."""
    from huggingface_hub import snapshot_download
    from mlx_vlm.models.inkling2.config import ModelConfig
    from mlx_vlm.models.inkling2.language import LanguageModel
    from transformers import AutoTokenizer

    p = Path(model_id_or_path)
    if p.exists():
        model_dir = p
    else:
        model_dir = Path(
            snapshot_download(
                repo_id=model_id_or_path,
                ignore_patterns=["*vision*", "*visual*", "*mtp*"],
            )
        )

    raw_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    model_cfg = ModelConfig.from_dict(raw_cfg)
    lm = LanguageModel(model_cfg.text_config)

    # Apply per-layer mixed quantization (affine / nvfp4 / mxfp8) strictly for language_model
    quant_cfg = raw_cfg.get("quantization") or raw_cfg.get("quantization_config")
    if quant_cfg and isinstance(quant_cfg, dict) and "group_size" in quant_cfg and "bits" in quant_cfg:
        def _class_predicate(path: str, module: nn.Module) -> bool | dict[str, Any]:
            if not hasattr(module, "to_quantized"):
                return False
            full = f"language_model.{path}"
            entry = quant_cfg.get(full)
            if isinstance(entry, dict):
                return entry
            if path in quant_cfg and isinstance(quant_cfg[path], dict):
                return quant_cfg[path]
            return False

        nn.quantize(
            lm,
            group_size=quant_cfg["group_size"],
            bits=quant_cfg["bits"],
            mode=quant_cfg.get("mode", "affine"),
            class_predicate=_class_predicate,
        )

    # Stream ONLY shards containing language_model weights, skipping vision_tower / mtp immediately!
    idx_file = model_dir / "model.safetensors.index.json"
    if idx_file.exists():
        wmap = json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map", {})
        needed_shards = sorted(
            {
                shard
                for k, shard in wmap.items()
                if not k.startswith(("vision_tower.", "model.visual.", "mtp.", "model.mtp."))
            }
        )
        sf_files = [model_dir / s for s in needed_shards]
    else:
        sf_files = sorted(model_dir.glob("*.safetensors"))
    if not sf_files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

    lm_weights: dict[str, mx.array] = {}
    skipped_vision = 0
    for sf in sf_files:
        shards = mx.load(str(sf))
        for k, v in shards.items():
            if k.startswith(("vision_tower.", "model.visual.", "mtp.", "model.mtp.")):
                skipped_vision += 1
                continue
            if k.startswith("language_model."):
                lm_weights[k[len("language_model.") :]] = v
            else:
                lm_weights[k] = v
        del shards
        gc.collect()

    # Wrap nvfp4 QuantizedSwitchLinear/QuantizedLinear modules carrying weight_scale_2 / weight_global_scale
    from mlx_vlm.quantization.nvfp4 import replace_scaled_quantized_linears

    replace_scaled_quantized_linears(lm, lm_weights)
    lm.load_weights(list(lm_weights.items()), strict=False)
    mx.eval(lm.parameters())
    del lm_weights
    gc.collect()
    mx.clear_cache()

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
    meta = {
        "model_dir": str(model_dir),
        "skipped_non_text_tensors": skipped_vision,
        "hidden_size": model_cfg.text_config.hidden_size,
        "num_hidden_layers": model_cfg.text_config.num_hidden_layers,
        "active_memory_gb": round(mx.get_active_memory() / (1024**3), 3),
        "peak_memory_gb": round(mx.get_peak_memory() / (1024**3), 3),
    }
    return lm, tokenizer, meta


def save_mlx_lora_adapter(
    lm: nn.Module,
    output_dir: Path,
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Save ALL attached LoRA tensors (frozen + trainable) to `adapters.safetensors` + `adapter_config.json`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    # Prefix with `language_model.` and remap custom MLP hook keys to fadapt_tool's canonical aliases (#130).
    weights: dict[str, mx.array] = {}
    for k, v in tree_flatten(lm.parameters()):
        if not (k.endswith(".lora_a") or k.endswith(".lora_b")):
            continue
        mapped_k = k.replace(".mlp.gate_lora.", ".mlp.gate.").replace(".mlp_resid_lora.", ".mlp_resid.")
        full_k = mapped_k if mapped_k.startswith("language_model.") else f"language_model.{mapped_k}"
        weights[full_k] = v
    mx.eval(weights)
    sf_path = output_dir / "adapters.safetensors"
    mx.save_safetensors(str(sf_path), weights)

    cfg = {
        "fine_tune_type": "lora",
        "lora_parameters": {
            "rank": meta["rank"],
            "alpha": meta["alpha"],
            "scale": meta["scale"],
            "keys": meta["target_modules"],
        },
        "layers": meta["layers"],
        "num_tensors": len(weights),
        "dtype": meta["lora_dtype"],
    }
    (output_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    size_mb = round(sf_path.stat().st_size / (1024 * 1024), 2)
    return {"adapter_file": str(sf_path), "size_mb": size_mb, "num_tensors": len(weights)}


def load_mlx_lora_weights(
    lm: nn.Module,
    adapter_dir: Path | str,
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """Load saved MLX LoRA safetensors into an Inkling-2 model with attached LoRA modules.

    Reverses `save_mlx_lora_adapter()` canonical key remapping:
    - strips leading `language_model.`
    - `.mlp.gate.` -> `.mlp.gate_lora.`
    - `.mlp_resid.` -> `.mlp_resid_lora.`
    """
    path = Path(adapter_dir)
    if path.is_dir():
        sf_path = path / "adapters.safetensors"
        cfg_path = path / "adapter_config.json"
    else:
        sf_path = path
        cfg_path = path.parent / "adapter_config.json"
    if not sf_path.exists():
        raise FileNotFoundError(f"Adapter weights file not found: {sf_path}")

    raw_weights = mx.load(str(sf_path))
    remapped: dict[str, mx.array] = {}
    for k, v in raw_weights.items():
        lk = k[len("language_model.") :] if k.startswith("language_model.") else k
        lk = lk.replace(".mlp.gate.", ".mlp.gate_lora.").replace(".mlp_resid.", ".mlp_resid_lora.")
        remapped[lk] = v

    expected = dict(tree_flatten(lm.trainable_parameters()))
    if not expected:
        raise ValueError("Model has no attached trainable LoRA parameters; call attach_fadapt_lora() first.")

    updates: list[tuple[str, mx.array]] = []
    missing: list[str] = []
    shape_errors: list[str] = []
    for key, target in expected.items():
        if key not in remapped:
            missing.append(key)
            continue
        src = remapped[key]
        if tuple(src.shape) != tuple(target.shape):
            shape_errors.append(f"{key}: file={tuple(src.shape)} vs model={tuple(target.shape)}")
            continue
        updates.append((key, src.astype(target.dtype)))

    extra = sorted(set(remapped.keys()) - set(expected.keys()))
    if shape_errors:
        raise ValueError(f"LoRA shape mismatch loading {sf_path}: {shape_errors[:5]}")
    if strict and (missing or extra):
        raise ValueError(
            f"LoRA key mismatch loading {sf_path}: missing={len(missing)} {missing[:3]}, extra={len(extra)} {extra[:3]}"
        )

    lm.update(tree_unflatten(updates))
    mx.eval(lm.trainable_parameters())

    cfg: dict[str, Any] = {}
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    return {
        "adapter_file": str(sf_path),
        "loaded_tensors": len(updates),
        "missing_tensors": len(missing),
        "extra_tensors": len(extra),
        "config": cfg,
    }


def tokenize_masked_example(
    tokenizer: Any,
    record: dict[str, Any],
    max_seq_length: int,
) -> tuple[list[int], int] | None:
    """Render `(input_ids, target_start)` for one assistant-turn trajectory example."""
    msgs = record["messages"]
    tools = record.get("tools") or None
    if not msgs or msgs[-1].get("role") != "assistant":
        return None
    full_text = tokenizer.apply_chat_template(
        msgs,
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    prompt_text = tokenizer.apply_chat_template(
        msgs[:-1],
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    # Align target_start precisely with the first token of the assistant turn
    # (note: enable_thinking=False templates may emit `<|message_model|><|content_text|>`
    # only for text turns, so fall back to longest common prefix if needed).
    target_start = len(prompt_ids)
    if target_start >= len(full_ids) or list(full_ids[:target_start]) != list(prompt_ids):
        lcp = 0
        lim = min(len(full_ids), len(prompt_ids))
        while lcp < lim and full_ids[lcp] == prompt_ids[lcp]:
            lcp += 1
        target_start = lcp
    if len(full_ids) <= target_start + 1:
        return None
    if len(full_ids) > max_seq_length:
        return None
    return list(full_ids), target_start


def should_early_stop(
    recent_losses: list[float],
    min_train_loss: float | None,
    window: int = 10,
) -> bool:
    """Return True when rolling mean of last `window` train losses <= `min_train_loss`."""
    if min_train_loss is None or len(recent_losses) < window:
        return False
    tail = recent_losses[-window:]
    return (sum(tail) / len(tail)) <= float(min_train_loss)


def train_inkling2_lora(
    model_id: str,
    train_jsonl: Path,
    valid_jsonl: Path,
    output_adapter_dir: Path,
    summary_json: Path,
    layers: list[int] | None = None,
    target_modules: tuple[str, ...] = DEFAULT_TARGET_MODULES,
    rank: int = 8,
    alpha: float = 16.0,
    lr: float = 3e-5,
    min_lr: float | None = None,
    warmup_steps: int | None = None,
    weight_decay: float = 0.01,
    min_train_loss: float | None = None,
    early_stop_window: int = 10,
    steps: int = 80,
    grad_accum: int = 4,
    max_seq_length: int = 1536,
    eval_every: int = 20,
    val_samples: int = 16,
    seed: int = 42,
    use_checkpoint: bool = True,
) -> dict[str, Any]:
    """Run memory-safe text-only MLX LoRA training on Inkling-2-Mini."""
    mx.reset_peak_memory()
    t_load = time.monotonic()
    lm, tokenizer, load_meta = load_inkling2_text_only(model_id)
    load_secs = round(time.monotonic() - t_load, 2)
    print(f"Loaded text-only Inkling-2 in {load_secs}s: {json.dumps(load_meta)}", flush=True)

    lora_meta = attach_fadapt_lora(
        lm,
        layer_ids=layers,
        target_modules=target_modules,
        rank=rank,
        alpha=alpha,
        dropout=0.0,
        lora_dtype=mx.bfloat16,
        seed=seed,
    )
    print(f"Attached LoRA: {json.dumps(lora_meta)}", flush=True)

    # Pre-tokenize cleanly & drop examples exceeding max_seq_length
    def _load_tok(path: Path) -> list[tuple[list[int], int]]:
        items: list[tuple[list[int], int]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                tok = tokenize_masked_example(tokenizer, json.loads(line), max_seq_length)
                if tok is not None:
                    items.append(tok)
        return items

    train_data = _load_tok(train_jsonl)
    valid_data = _load_tok(valid_jsonl)[:val_samples]
    if not train_data:
        raise ValueError(f"No training examples fit within max_seq_length={max_seq_length}")
    print(
        f"Tokenized train={len(train_data)} valid={len(valid_data)} "
        f"(max_seq={max_seq_length}, avg_len={sum(len(x[0]) for x in train_data)/len(train_data):.0f})",
        flush=True,
    )

    # Cosine decay schedule with configurable warmup & floor
    warmup = warmup_steps if warmup_steps is not None else max(5, steps // 10)
    lr_end = min_lr if min_lr is not None else (lr * 0.1)
    sched = optim.join_schedules(
        [
            optim.linear_schedule(lr * 0.1, lr, warmup),
            optim.cosine_decay(lr, max(1, steps - warmup), lr_end),
        ],
        [warmup],
    )
    optimizer = optim.AdamW(learning_rate=sched, weight_decay=float(weight_decay))

    def _loss_fn(model: nn.Module, inp: mx.array, t_start: int) -> mx.array:
        loss, _ = chunked_masked_ce_loss(model, inp, t_start, use_checkpoint=use_checkpoint)
        return loss

    loss_and_grad = nn.value_and_grad(lm, _loss_fn)

    def _eval_val() -> float:
        lm.eval()
        losses: list[float] = []
        with patch_inkling2_for_training():
            for ids, t_start in valid_data:
                x_arr = mx.array([ids], dtype=mx.int32)
                loss, _ = chunked_masked_ce_loss(lm, x_arr, t_start, use_checkpoint=False)
                mx.eval(loss)
                losses.append(float(loss.item()))
        mx.clear_cache()
        lm.train()
        return round(sum(losses) / max(1, len(losses)), 4)

    train_curve: list[dict[str, Any]] = []
    val_curve: list[dict[str, Any]] = []

    val0 = _eval_val()
    val_curve.append({"step": 0, "val_loss": val0})
    best_val = val0
    best_weights = tree_map(lambda a: mx.array(a), lm.trainable_parameters())
    print(f"step   0 | val_loss={val0:.4f} | peak_mem={mx.get_peak_memory()/1024**3:.2f} GB", flush=True)

    t0 = time.monotonic()
    idx_cursor = 0
    recent_train_losses: list[float] = []
    early_stopped_at: int | None = None
    best_step = 0
    lm.train()
    with patch_inkling2_for_training():
        for step in range(1, steps + 1):
            accum_grads = None
            step_loss = 0.0
            for _ in range(grad_accum):
                ids, t_start = train_data[idx_cursor % len(train_data)]
                idx_cursor += 1
                x_arr = mx.array([ids], dtype=mx.int32)
                loss, grads = loss_and_grad(lm, x_arr, t_start)
                if accum_grads is None:
                    accum_grads = grads
                else:
                    accum_grads = tree_map(lambda a, b: a + b, accum_grads, grads)
                mx.eval(loss, accum_grads)
                step_loss += float(loss.item())
                mx.clear_cache()

            avg_grads = tree_map(lambda g: g / float(grad_accum), accum_grads)
            # Clip gradient norm to keep bf16 LoRA updates gentle and stable
            grad_norm_sq = sum(float(mx.sum(g.astype(mx.float32) * g.astype(mx.float32)).item()) for _, g in tree_flatten(avg_grads))
            grad_norm = math.sqrt(grad_norm_sq)
            if grad_norm > 1.0:
                avg_grads = tree_map(lambda g: g * (1.0 / (grad_norm + 1e-6)), avg_grads)

            optimizer.update(lm, avg_grads)
            mx.eval(lm.trainable_parameters(), optimizer.state)
            del accum_grads, avg_grads
            mx.clear_cache()

            avg_loss = round(step_loss / grad_accum, 4)
            recent_train_losses.append(avg_loss)
            peak_gb = round(mx.get_peak_memory() / (1024**3), 3)
            if step <= 5 or step % 5 == 0 or step == steps:
                elapsed = round(time.monotonic() - t0, 1)
                print(
                    f"step {step:3d}/{steps} | train_loss={avg_loss:.4f} | gnorm={grad_norm:.3f} | "
                    f"peak_mem={peak_gb:.2f} GB | elapsed={elapsed}s",
                    flush=True,
                )
                train_curve.append({"step": step, "train_loss": avg_loss, "peak_mem_gb": peak_gb})

            if step % eval_every == 0 or step == steps:
                vloss = _eval_val()
                val_curve.append({"step": step, "val_loss": vloss})
                print(f"step {step:3d}/{steps} | val_loss={vloss:.4f} (best={best_val:.4f})", flush=True)
                if vloss <= best_val:
                    best_val = vloss
                    best_step = step
                    best_weights = tree_map(lambda a: mx.array(a), lm.trainable_parameters())

            if should_early_stop(recent_train_losses, min_train_loss, window=early_stop_window):
                early_stopped_at = step
                rolling = sum(recent_train_losses[-early_stop_window:]) / early_stop_window
                print(
                    f"EARLY STOP at step {step}: rolling_{early_stop_window}_train_loss={rolling:.4f} <= {min_train_loss}",
                    flush=True,
                )
                if step % eval_every != 0 and step != steps:
                    vloss = _eval_val()
                    val_curve.append({"step": step, "val_loss": vloss})
                    print(f"step {step:3d}/{steps} | final_val_loss={vloss:.4f} (best={best_val:.4f})", flush=True)
                    if vloss <= best_val:
                        best_val = vloss
                        best_step = step
                        best_weights = tree_map(lambda a: mx.array(a), lm.trainable_parameters())
                break

    # Restore best-val checkpoint before saving
    lm.update(best_weights)
    mx.eval(lm.trainable_parameters())
    saved = save_mlx_lora_adapter(lm, output_adapter_dir, lora_meta)

    summary = {
        "model": model_id,
        "load_meta": load_meta,
        "load_seconds": load_secs,
        "lora_meta": lora_meta,
        "steps": steps,
        "steps_completed": early_stopped_at or steps,
        "early_stopped_at": early_stopped_at,
        "best_step": best_step,
        "weight_decay": float(weight_decay),
        "min_train_loss": min_train_loss,
        "grad_accum": grad_accum,
        "lr": lr,
        "max_seq_length": max_seq_length,
        "train_examples_used": len(train_data),
        "valid_examples_used": len(valid_data),
        "train_elapsed_seconds": round(time.monotonic() - t0, 2),
        "peak_mem_gb": round(mx.get_peak_memory() / (1024**3), 3),
        "initial_val_loss": val0,
        "best_val_loss": best_val,
        "train_curve": train_curve,
        "val_curve": val_curve,
        "saved_adapter": saved,
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def probe_best_train_layers(
    lm: nn.Module,
    sample_ids: list[int],
    sample_start: int,
    *,
    candidates: tuple[tuple[int, int], ...] = ((12, 23), (15, 23), (18, 23)),
    max_peak_gb: float = 24.5,
    max_step_seconds: float = 90.0,
    use_checkpoint: bool = True,
) -> tuple[list[int], list[dict[str, Any]]]:
    """Probe deepest swap-free trainable layer range via 1 forward+backward pass (no weight update).

    Freezes layers outside each candidate `[lo, hi]` range, times one worst-case
    sequence backward pass, checks `peak_mem <= max_peak_gb` and `elapsed <= max_step_seconds`,
    and falls back to the last candidate (`L18..L23`) if earlier candidates exceed budget.
    """
    arr = mx.array([sample_ids], dtype=mx.int32)
    results: list[dict[str, Any]] = []
    chosen: list[int] | None = None

    def _probe_loss(model: nn.Module, inp: mx.array, t_start: int) -> mx.array:
        _, mp, _ = sequence_target_logprob(model, inp, t_start, use_checkpoint=use_checkpoint)
        return -mp

    for lo, hi in candidates:
        for idx, lyr in enumerate(lm.model.layers):
            if lo <= idx <= hi:
                lyr.unfreeze(keys=["lora_a", "lora_b"], recurse=True)
            else:
                lyr.freeze()
        active_trainable = tree_flatten(lm.trainable_parameters())
        active_params = sum(p.size for _, p in active_trainable)

        mx.clear_cache()
        mx.reset_peak_memory()
        lm.train()
        t0 = time.monotonic()
        with patch_inkling2_for_training():
            loss, grads = nn.value_and_grad(lm, _probe_loss)(lm, arr, sample_start)
            mx.eval(loss, grads)
        elapsed_s = round(time.monotonic() - t0, 2)
        peak_gb = round(mx.get_peak_memory() / (1024**3), 3)
        del grads, loss
        mx.clear_cache()

        ok = (peak_gb <= float(max_peak_gb)) and (elapsed_s < float(max_step_seconds))
        rec = {
            "range": [int(lo), int(hi)],
            "trainable_tensors": len(active_trainable),
            "trainable_params": int(active_params),
            "seq_len": len(sample_ids),
            "peak_mem_gb": peak_gb,
            "step_seconds": elapsed_s,
            "within_budget": ok,
        }
        results.append(rec)
        print(f"  probe L{lo:02d}..L{hi:02d}: {json.dumps(rec)}", flush=True)
        if ok and chosen is None:
            chosen = list(range(int(lo), int(hi) + 1))
            break

    if chosen is None:
        lo, hi = candidates[-1]
        chosen = list(range(int(lo), int(hi) + 1))
    return chosen, results


def probe_max_seq_for_layers(
    lm: nn.Module,
    *,
    train_layers: tuple[int, ...] | list[int] = (18, 19, 20, 21, 22, 23),
    candidate_seqs: tuple[int, ...] = (5120, 4096, 3584, 3072),
    max_mem_gb: float = 24.5,
    completion_tokens: int = 512,
    use_checkpoint: bool = True,
) -> tuple[int, list[dict[str, Any]]]:
    """Select the longest swap-free `max_seq_length` for `train_layers` via 1 worst-case fwd+bwd pass.

    Projects logits only over the final `completion_tokens` positions (matching real
    `dashboard_extend` completions), stops at the first candidate with `peak_mem_gb <= max_mem_gb`,
    and falls back to the smallest candidate if none fit.
    """
    tl_set = set(int(i) for i in train_layers)
    for idx, lyr in enumerate(lm.model.layers):
        if idx in tl_set:
            lyr.unfreeze(keys=["lora_a", "lora_b"], recurse=True)
        else:
            lyr.freeze()

    vocab_hi = max(2, int(getattr(lm.config, "unpadded_vocab_size", 1000)))
    results: list[dict[str, Any]] = []
    chosen: int | None = None

    def _probe_loss(model: nn.Module, inp: mx.array, t_start: int) -> mx.array:
        _, mp, _ = sequence_target_logprob(model, inp, t_start, use_checkpoint=use_checkpoint)
        return -mp

    for seq_len in candidate_seqs:
        s_len = int(seq_len)
        t_start = max(1, s_len - int(completion_tokens))
        arr = mx.random.randint(0, min(vocab_hi, 1000), (1, s_len), dtype=mx.int32)
        mx.clear_cache()
        mx.reset_peak_memory()
        lm.train()
        t0 = time.monotonic()
        oom_err: str | None = None
        peak_gb = float("inf")
        elapsed_s = 0.0
        try:
            with patch_inkling2_for_training():
                loss, grads = nn.value_and_grad(lm, _probe_loss)(lm, arr, t_start)
                mx.eval(loss, grads)
            elapsed_s = round(time.monotonic() - t0, 2)
            peak_gb = round(mx.get_peak_memory() / (1024**3), 3)
            del grads, loss
        except (RuntimeError, MemoryError) as exc:
            oom_err = str(exc)[:200]
            elapsed_s = round(time.monotonic() - t0, 2)
        del arr
        mx.clear_cache()

        ok = (oom_err is None) and (peak_gb <= float(max_mem_gb))
        rec: dict[str, Any] = {
            "seq_len": s_len,
            "completion_tokens": min(int(completion_tokens), s_len - 1),
            "peak_mem_gb": peak_gb if math.isfinite(peak_gb) else None,
            "step_seconds": elapsed_s,
            "within_budget": ok,
        }
        if oom_err is not None:
            rec["error"] = oom_err
        results.append(rec)
        print(f"  probe_seq {s_len}: {json.dumps(rec)}", flush=True)
        if ok:
            chosen = s_len
            break

    if chosen is None:
        chosen = int(candidate_seqs[-1])
    return chosen, results


def log_surviving_pair_counts(
    raw_records: list[dict[str, Any]],
    kept_indices: list[int],
    label: str = "train",
) -> dict[str, int]:
    """Count and print per-category DPO pairs surviving `max_seq_length` filtering."""
    raw_by_cat: dict[str, int] = {}
    kept_by_cat: dict[str, int] = {}
    kept_set = set(kept_indices)
    for idx, rec in enumerate(raw_records):
        cat = str(rec.get("task_category", "unknown"))
        raw_by_cat[cat] = raw_by_cat.get(cat, 0) + 1
        if idx in kept_set:
            kept_by_cat[cat] = kept_by_cat.get(cat, 0) + 1
    summary_parts = [f"{c}:{kept_by_cat.get(c, 0)}/{raw_by_cat[c]}" for c in sorted(raw_by_cat)]
    print(f"  surviving[{label}] ({len(kept_indices)}/{len(raw_records)}): " + ", ".join(summary_parts), flush=True)
    return dict(sorted(kept_by_cat.items()))


def train_inkling2_rft_dpo(
    model_id: str,
    pairs_jsonl: Path,
    output_adapter_dir: Path,
    summary_json: Path,
    *,
    init_adapter_dir: Path | None = None,
    valid_pairs_jsonl: Path | None = None,
    sft_jsonl: Path | None = None,
    ref_cache_path: Path | None = None,
    layers: list[int] | None = None,
    train_layers: list[int] | None = None,
    auto_probe_layers: bool = False,
    auto_probe_max_seq: bool = False,
    probe_seq_candidates: tuple[int, ...] = (5120, 4096, 3584, 3072),
    probe_max_peak_gb: float = 24.5,
    probe_max_step_seconds: float = 90.0,
    target_modules: tuple[str, ...] = ALL_FADAPT_MODULES,
    rank: int = 32,
    alpha: float = 64.0,
    lr: float = 1.5e-5,
    min_lr: float = 3e-6,
    warmup_steps: int | None = None,
    weight_decay: float = 0.05,
    beta: float = 1.0,
    sft_weight: float = 0.25,
    sft_every: int = 4,
    min_train_loss: float | None = 0.08,
    early_stop_window: int = 10,
    steps: int = 100,
    grad_accum: int = 4,
    max_seq_length: int = 2048,
    eval_every: int = 20,
    val_samples: int = 24,
    seed: int = 42,
    use_checkpoint: bool = True,
) -> dict[str, Any]:
    """Warm-started length-normalized DPO + SFT LoRA trainer for Inkling-2-Mini.

    Precomputes frozen reference `mean_logp` values once prior to optimization
    (zero second model copy in RAM) and decomposes each pair's backward pass
    into separate chosen and rejected passes via the exact closed-form DPO
    chain rule:
        z = beta * ((pi_c - ref_c) - (pi_r - ref_r))
        dL/d(pi_c) = -(beta * sigmoid(-z) + sft_weight)
        dL/d(pi_r) = +(beta * sigmoid(-z))
    This yields gradients identical to `chunked_dpo_sft_loss()` while keeping
    peak activation memory equal to single-sequence SFT.
    """
    if "neutrino" in str(model_id).lower() or "fermion" in str(model_id).lower():
        raise ValueError(f"LICENSE VIOLATION: model_id must be Apache-2.0 Inkling-2-Mini, got {model_id!r}")

    mx.reset_peak_memory()
    t_load = time.monotonic()
    lm, tokenizer, load_meta = load_inkling2_text_only(model_id)
    load_secs = round(time.monotonic() - t_load, 2)
    print(f"Loaded text-only Inkling-2 in {load_secs}s: {json.dumps(load_meta)}", flush=True)

    lora_meta = attach_fadapt_lora(
        lm,
        layer_ids=layers,
        target_modules=target_modules,
        rank=rank,
        alpha=alpha,
        dropout=0.0,
        lora_dtype=mx.bfloat16,
        seed=seed,
    )
    init_meta: dict[str, Any] | None = None
    if init_adapter_dir is not None:
        init_meta = load_mlx_lora_weights(lm, init_adapter_dir, strict=True)
        print(f"Warm-started LoRA from {init_meta['adapter_file']} ({init_meta['loaded_tensors']} tensors)", flush=True)
    else:
        print(f"Attached fresh LoRA: {json.dumps(lora_meta)}", flush=True)

    if train_layers is not None:
        tl_set = set(int(i) for i in train_layers)
        for idx, lyr in enumerate(lm.model.layers):
            if idx not in tl_set:
                lyr.freeze()
        active_trainable = tree_flatten(lm.trainable_parameters())
        active_params = sum(p.size for _, p in active_trainable)
        print(
            f"Froze non-train layers; optimizing layers={sorted(tl_set)} "
            f"({len(active_trainable)} tensors, {active_params:,} params); "
            f"all {lora_meta['trainable_tensors']} warm-started tensors will be saved.",
            flush=True,
        )

    def _load_pairs_with_cats(path: Path, seq_lim: int) -> tuple[list[tuple[list[int], int, list[int], int]], list[dict[str, Any]], list[int]]:
        items: list[tuple[list[int], int, list[int], int]] = []
        raw_recs: list[dict[str, Any]] = []
        kept_idxs: list[int] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                idx = len(raw_recs)
                raw_recs.append(rec)
                c_tok = tokenize_masked_example(tokenizer, rec["chosen"], seq_lim)
                r_tok = tokenize_masked_example(tokenizer, rec["rejected"], seq_lim)
                if c_tok is not None and r_tok is not None:
                    items.append((c_tok[0], c_tok[1], r_tok[0], r_tok[1]))
                    kept_idxs.append(idx)
        return items, raw_recs, kept_idxs

    def _load_sft(path: Path, seq_lim: int) -> list[tuple[list[int], int]]:
        items: list[tuple[list[int], int]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                tok = tokenize_masked_example(tokenizer, json.loads(line), seq_lim)
                if tok is not None:
                    items.append(tok)
        return items

    seq_probe_results: list[dict[str, Any]] | None = None
    if auto_probe_max_seq:
        target_probe_layers = train_layers if train_layers is not None else list(range(18, 24))
        print(
            f"Probing longest swap-free max_seq for layers={target_probe_layers} "
            f"candidates={probe_seq_candidates} max_mem_gb={probe_max_peak_gb}...",
            flush=True,
        )
        max_seq_length, seq_probe_results = probe_max_seq_for_layers(
            lm,
            train_layers=target_probe_layers,
            candidate_seqs=probe_seq_candidates,
            max_mem_gb=probe_max_peak_gb,
            use_checkpoint=use_checkpoint,
        )
        print(f"Auto-selected max_seq_length={max_seq_length}", flush=True)

    all_pairs, all_raw_pairs, all_kept_idxs = _load_pairs_with_cats(pairs_jsonl, max_seq_length)
    train_pairs_by_cat: dict[str, int]
    valid_pairs_by_cat: dict[str, int]
    if valid_pairs_jsonl is not None and valid_pairs_jsonl.exists():
        train_pairs = all_pairs
        train_pairs_by_cat = log_surviving_pair_counts(all_raw_pairs, all_kept_idxs, label="train")
        val_all, val_raw, val_kept = _load_pairs_with_cats(valid_pairs_jsonl, max_seq_length)
        val_pairs = val_all[:val_samples]
        valid_pairs_by_cat = log_surviving_pair_counts(val_raw, val_kept[:val_samples], label="val")
    else:
        n_val = max(1, min(val_samples, len(all_pairs) // 8)) if len(all_pairs) >= 8 else max(1, len(all_pairs) // 4)
        val_pairs = all_pairs[-n_val:] if len(all_pairs) > n_val else all_pairs[:n_val]
        train_pairs = all_pairs[:-n_val] if len(all_pairs) > n_val else all_pairs
        train_pairs_by_cat = log_surviving_pair_counts(all_raw_pairs, all_kept_idxs[:-n_val] if len(all_pairs) > n_val else all_kept_idxs, label="train")
        valid_pairs_by_cat = log_surviving_pair_counts(all_raw_pairs, all_kept_idxs[-n_val:] if len(all_pairs) > n_val else all_kept_idxs[:n_val], label="val")

    if not train_pairs:
        raise ValueError(f"No DPO pairs fit within max_seq_length={max_seq_length} from {pairs_jsonl}")

    sft_data = _load_sft(sft_jsonl, max_seq_length) if (sft_jsonl is not None and sft_jsonl.exists()) else []
    print(
        f"Tokenized train_pairs={len(train_pairs)} val_pairs={len(val_pairs)} "
        f"sft_replay={len(sft_data)} (max_seq={max_seq_length})",
        flush=True,
    )

    probe_results: list[dict[str, Any]] | None = None
    if auto_probe_layers and train_layers is None:
        # Pick longest tokenized training sequence for worst-case RAM & timing probe
        longest_seq = max(
            ((c_ids, c_start) for c_ids, c_start, _, _ in train_pairs),
            key=lambda x: len(x[0]),
        )
        longest_rej = max(
            ((r_ids, r_start) for _, _, r_ids, r_start in train_pairs),
            key=lambda x: len(x[0]),
        )
        probe_ids, probe_start = longest_seq if len(longest_seq[0]) >= len(longest_rej[0]) else longest_rej
        print(f"Probing deepest swap-free layer range on worst-case seq_len={len(probe_ids)}...", flush=True)
        train_layers, probe_results = probe_best_train_layers(
            lm,
            probe_ids,
            probe_start,
            max_peak_gb=probe_max_peak_gb,
            max_step_seconds=probe_max_step_seconds,
            use_checkpoint=use_checkpoint,
        )
        tl_set = set(train_layers)
        for idx, lyr in enumerate(lm.model.layers):
            if idx in tl_set:
                lyr.unfreeze(keys=["lora_a", "lora_b"], recurse=True)
            else:
                lyr.freeze()
        active_trainable = tree_flatten(lm.trainable_parameters())
        active_params = sum(p.size for _, p in active_trainable)
        print(
            f"Auto-selected train_layers={sorted(tl_set)} ({len(active_trainable)} tensors, {active_params:,} params)",
            flush=True,
        )

    # Precompute (or load cached) frozen reference mean log-probs ONCE (no second model copy in RAM!)
    # Runs in eval mode WITHOUT patch_inkling2_for_training() so it uses the fast fused Metal kernel.
    t_ref = time.monotonic()
    lm.eval()

    import hashlib

    def _pair_sig(p: tuple[list[int], int, list[int], int]) -> str:
        c_ids, c_start, r_ids, r_start = p
        h = hashlib.sha256(json.dumps([c_ids, c_start, r_ids, r_start]).encode()).hexdigest()
        return h[:20]

    ref_cache: dict[str, list[float]] = {}
    if ref_cache_path is not None and ref_cache_path.exists():
        ref_cache = json.loads(ref_cache_path.read_text(encoding="utf-8"))

    def _precompute_refs(label: str, pairs: list[tuple[list[int], int, list[int], int]]) -> list[tuple[float, float]]:
        refs: list[tuple[float, float]] = []
        cache_dirty = False
        for i, p in enumerate(pairs, start=1):
            sig = _pair_sig(p)
            if sig in ref_cache:
                rc_val, rr_val = float(ref_cache[sig][0]), float(ref_cache[sig][1])
                refs.append((rc_val, rr_val))
                continue
            c_ids, c_start, r_ids, r_start = p
            _, rc_mean, _ = sequence_target_logprob(
                lm, mx.array([c_ids], dtype=mx.int32), c_start, use_checkpoint=False
            )
            mx.eval(rc_mean)
            rc_val = float(rc_mean.item())
            mx.clear_cache()

            _, rr_mean, _ = sequence_target_logprob(
                lm, mx.array([r_ids], dtype=mx.int32), r_start, use_checkpoint=False
            )
            mx.eval(rr_mean)
            rr_val = float(rr_mean.item())
            mx.clear_cache()
            ref_cache[sig] = [rc_val, rr_val]
            cache_dirty = True
            refs.append((rc_val, rr_val))
            if i == 1 or i % 5 == 0 or i == len(pairs):
                print(
                    f"  ref[{label}] {i}/{len(pairs)} | peak_mem={mx.get_peak_memory()/1024**3:.2f} GB | elapsed={time.monotonic()-t_ref:.1f}s",
                    flush=True,
                )
        if cache_dirty and ref_cache_path is not None:
            ref_cache_path.parent.mkdir(parents=True, exist_ok=True)
            ref_cache_path.write_text(json.dumps(ref_cache), encoding="utf-8")
        return refs

    train_refs = _precompute_refs("train", train_pairs)
    val_refs = _precompute_refs("val", val_pairs)
    ref_secs = round(time.monotonic() - t_ref, 2)
    print(f"Precomputed/loaded frozen ref log-probs in {ref_secs}s", flush=True)

    warmup = warmup_steps if warmup_steps is not None else max(5, steps // 10)
    sched = optim.join_schedules(
        [
            optim.linear_schedule(lr * 0.1, lr, warmup),
            optim.cosine_decay(lr, max(1, steps - warmup), min_lr),
        ],
        [warmup],
    )
    optimizer = optim.AdamW(learning_rate=sched, weight_decay=float(weight_decay))

    def _weighted_mean_logp_loss(model: nn.Module, inp: mx.array, t_start: int, weight: float) -> mx.array:
        _, mean_logp, _ = sequence_target_logprob(model, inp, t_start, use_checkpoint=use_checkpoint)
        return mx.array(float(weight), dtype=mx.float32) * mean_logp

    weighted_logp_grad = nn.value_and_grad(lm, _weighted_mean_logp_loss)

    def _sft_loss_fn(model: nn.Module, inp: mx.array, t_start: int) -> mx.array:
        loss, _ = chunked_masked_ce_loss(model, inp, t_start, use_checkpoint=use_checkpoint)
        return loss

    sft_loss_and_grad = nn.value_and_grad(lm, _sft_loss_fn)

    def _eval_val() -> dict[str, float]:
        lm.eval()
        dpo_losses: list[float] = []
        nll_losses: list[float] = []
        margins: list[float] = []
        accs: list[float] = []
        for (c_ids, c_start, r_ids, r_start), (ref_c, ref_r) in zip(val_pairs, val_refs):
            _, m = chunked_dpo_sft_loss(
                lm,
                mx.array([c_ids], dtype=mx.int32),
                c_start,
                mx.array([r_ids], dtype=mx.int32),
                r_start,
                ref_c,
                ref_r,
                beta=beta,
                sft_weight=sft_weight,
                use_checkpoint=False,
            )
            mx.eval(m["loss_dpo"], m["nll_chosen"], m["dpo_margin"], m["dpo_acc"])
            dpo_losses.append(float(m["loss_dpo"].item()))
            nll_losses.append(float(m["nll_chosen"].item()))
            margins.append(float(m["dpo_margin"].item()))
            accs.append(float(m["dpo_acc"].item()))
            mx.clear_cache()
        lm.train()
        n = max(1, len(dpo_losses))
        avg_dpo = sum(dpo_losses) / n
        avg_nll = sum(nll_losses) / n
        return {
            "val_loss": round(avg_dpo + float(sft_weight) * avg_nll, 4),
            "val_dpo_loss": round(avg_dpo, 4),
            "val_nll_chosen": round(avg_nll, 4),
            "val_margin": round(sum(margins) / n, 4),
            "val_dpo_acc": round(sum(accs) / n, 4),
        }

    train_curve: list[dict[str, Any]] = []
    val_curve: list[dict[str, Any]] = []

    val0 = _eval_val()
    val_curve.append({"step": 0, **val0})
    best_val = val0["val_loss"]
    best_step = 0
    best_weights = tree_map(lambda a: mx.array(a), lm.trainable_parameters())
    print(f"step   0 | {json.dumps(val0)} | peak_mem={mx.get_peak_memory()/1024**3:.2f} GB", flush=True)

    t0 = time.monotonic()
    pair_cursor = 0
    sft_cursor = 0
    recent_train_losses: list[float] = []
    early_stopped_at: int | None = None
    nan_aborted_at: int | None = None

    lm.train()
    with patch_inkling2_for_training():
        for step in range(1, steps + 1):
            accum_grads = None
            step_loss = 0.0
            step_dpo = 0.0
            step_nll = 0.0
            step_acc = 0.0
            use_sft_slot = bool(sft_data) and (sft_every > 0) and (step % sft_every == 0)
            n_dpo_slots = grad_accum - (1 if use_sft_slot and grad_accum > 1 else 0)

            for _ in range(n_dpo_slots):
                idx = pair_cursor % len(train_pairs)
                pair_cursor += 1
                c_ids, c_start, r_ids, r_start = train_pairs[idx]
                ref_c, ref_r = train_refs[idx]
                c_arr = mx.array([c_ids], dtype=mx.int32)
                r_arr = mx.array([r_ids], dtype=mx.int32)

                # Forward-only scalars using fast fused Metal kernel (eval mode, no grad needed)
                # Saves peak RAM and cuts overhead vs running joint backward graph!
                from mlx_vlm.models.inkling2 import language as _ink2_lang
                _saved_mask = _ink2_lang.banded_additive_mask
                _ink2_lang.banded_additive_mask = _ORIG_BANDED_MASK if _ORIG_BANDED_MASK is not None else _saved_mask
                lm.eval()
                try:
                    _, pi_c_f, _ = sequence_target_logprob(lm, c_arr, c_start, use_checkpoint=False)
                    mx.eval(pi_c_f)
                    pc_val = float(pi_c_f.item())
                    mx.clear_cache()
                    _, pi_r_f, _ = sequence_target_logprob(lm, r_arr, r_start, use_checkpoint=False)
                    mx.eval(pi_r_f)
                    pr_val = float(pi_r_f.item())
                    mx.clear_cache()
                finally:
                    _ink2_lang.banded_additive_mask = _saved_mask
                    lm.train()

                z = float(beta) * ((pc_val - ref_c) - (pr_val - ref_r))
                # Numerically stable sigmoid(-z) and -log_sigmoid(z)
                if z >= 0:
                    sig_neg = math.exp(-z) / (1.0 + math.exp(-z))
                    dpo_loss_val = math.log1p(math.exp(-z))
                else:
                    ez = math.exp(z)
                    sig_neg = 1.0 / (1.0 + ez)
                    dpo_loss_val = -z + math.log1p(ez)
                nll_val = -pc_val
                pair_total = dpo_loss_val + float(sft_weight) * nll_val
                if not math.isfinite(pair_total):
                    nan_aborted_at = step
                    break

                w_c = -(float(beta) * sig_neg + float(sft_weight))
                w_r = +(float(beta) * sig_neg)

                _, g_c = weighted_logp_grad(lm, c_arr, c_start, w_c)
                if accum_grads is None:
                    accum_grads = g_c
                else:
                    accum_grads = tree_map(lambda a, b: a + b, accum_grads, g_c)
                mx.eval(accum_grads)
                del g_c
                mx.clear_cache()

                _, g_r = weighted_logp_grad(lm, r_arr, r_start, w_r)
                accum_grads = tree_map(lambda a, b: a + b, accum_grads, g_r)
                mx.eval(accum_grads)
                del g_r
                mx.clear_cache()

                step_loss += pair_total
                step_dpo += dpo_loss_val
                step_nll += nll_val
                step_acc += 1.0 if z > 0.0 else 0.0

            if nan_aborted_at is not None:
                print(f"ABORT: non-finite loss detected at step {step}", flush=True)
                break

            if use_sft_slot and grad_accum > 1:
                s_ids, s_start = sft_data[sft_cursor % len(sft_data)]
                sft_cursor += 1
                s_loss, g_s = sft_loss_and_grad(lm, mx.array([s_ids], dtype=mx.int32), s_start)
                accum_grads = tree_map(lambda a, b: a + b, accum_grads, g_s) if accum_grads is not None else g_s
                mx.eval(s_loss, accum_grads)
                step_loss += float(s_loss.item())
                del g_s
                mx.clear_cache()

            avg_grads = tree_map(lambda g: g / float(grad_accum), accum_grads)
            grad_norm_sq = sum(
                float(mx.sum(g.astype(mx.float32) * g.astype(mx.float32)).item())
                for _, g in tree_flatten(avg_grads)
            )
            grad_norm = math.sqrt(grad_norm_sq)
            if not math.isfinite(grad_norm):
                nan_aborted_at = step
                print(f"ABORT: non-finite grad_norm at step {step}", flush=True)
                break
            if grad_norm > 1.0:
                avg_grads = tree_map(lambda g: g * (1.0 / (grad_norm + 1e-6)), avg_grads)

            optimizer.update(lm, avg_grads)
            mx.eval(lm.trainable_parameters(), optimizer.state)
            del accum_grads, avg_grads
            mx.clear_cache()

            avg_loss = round(step_loss / grad_accum, 4)
            avg_dpo = round(step_dpo / max(1, n_dpo_slots), 4)
            avg_nll = round(step_nll / max(1, n_dpo_slots), 4)
            avg_acc = round(step_acc / max(1, n_dpo_slots), 4)
            recent_train_losses.append(avg_loss)
            peak_gb = round(mx.get_peak_memory() / (1024**3), 3)
            if step <= 5 or step % 5 == 0 or step == steps:
                elapsed = round(time.monotonic() - t0, 1)
                print(
                    f"step {step:3d}/{steps} | loss={avg_loss:.4f} (dpo={avg_dpo:.4f} nll={avg_nll:.4f} acc={avg_acc:.2f}) | "
                    f"gnorm={grad_norm:.3f} | peak_mem={peak_gb:.2f} GB | elapsed={elapsed}s",
                    flush=True,
                )
                train_curve.append(
                    {
                        "step": step,
                        "train_loss": avg_loss,
                        "dpo_loss": avg_dpo,
                        "nll_chosen": avg_nll,
                        "dpo_acc": avg_acc,
                        "peak_mem_gb": peak_gb,
                    }
                )

            if step % eval_every == 0 or step == steps:
                vstats = _eval_val()
                val_curve.append({"step": step, **vstats})
                print(f"step {step:3d}/{steps} | {json.dumps(vstats)} (best={best_val:.4f})", flush=True)
                if vstats["val_loss"] <= best_val and vstats["val_dpo_acc"] >= 0.50:
                    best_val = vstats["val_loss"]
                    best_step = step
                    best_weights = tree_map(lambda a: mx.array(a), lm.trainable_parameters())
                elif best_step == 0 and vstats["val_loss"] <= best_val:
                    best_val = vstats["val_loss"]
                    best_step = step
                    best_weights = tree_map(lambda a: mx.array(a), lm.trainable_parameters())

            if should_early_stop(recent_train_losses, min_train_loss, window=early_stop_window):
                early_stopped_at = step
                rolling = sum(recent_train_losses[-early_stop_window:]) / early_stop_window
                print(
                    f"EARLY STOP at step {step}: rolling_{early_stop_window}_train_loss={rolling:.4f} <= {min_train_loss}",
                    flush=True,
                )
                if step % eval_every != 0 and step != steps:
                    vstats = _eval_val()
                    val_curve.append({"step": step, **vstats})
                    if vstats["val_loss"] <= best_val:
                        best_val = vstats["val_loss"]
                        best_step = step
                        best_weights = tree_map(lambda a: mx.array(a), lm.trainable_parameters())
                break

    lm.update(best_weights)
    mx.eval(lm.trainable_parameters())
    saved = save_mlx_lora_adapter(lm, output_adapter_dir, lora_meta)

    summary = {
        "mode": "rft_dpo",
        "model": model_id,
        "init_adapter": str(init_adapter_dir) if init_adapter_dir else None,
        "load_meta": load_meta,
        "load_seconds": load_secs,
        "ref_precompute_seconds": ref_secs,
        "lora_meta": lora_meta,
        "train_layers": sorted(train_layers) if train_layers is not None else None,
        "layer_probe_results": probe_results,
        "seq_probe_results": seq_probe_results,
        "train_pairs_by_category": train_pairs_by_cat,
        "valid_pairs_by_category": valid_pairs_by_cat,
        "beta": float(beta),
        "sft_weight": float(sft_weight),
        "sft_every": int(sft_every),
        "steps": steps,
        "steps_completed": nan_aborted_at or early_stopped_at or steps,
        "early_stopped_at": early_stopped_at,
        "nan_aborted_at": nan_aborted_at,
        "best_step": best_step,
        "weight_decay": float(weight_decay),
        "min_train_loss": min_train_loss,
        "grad_accum": grad_accum,
        "lr": lr,
        "min_lr": min_lr,
        "max_seq_length": max_seq_length,
        "train_pairs_used": len(train_pairs),
        "valid_pairs_used": len(val_pairs),
        "sft_replay_used": len(sft_data),
        "train_elapsed_seconds": round(time.monotonic() - t0, 2),
        "peak_mem_gb": round(mx.get_peak_memory() / (1024**3), 3),
        "initial_val": val0,
        "best_val_loss": best_val,
        "train_curve": train_curve,
        "val_curve": val_curve,
        "saved_adapter": saved,
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Text-only MLX LoRA trainer for Inkling-2-Mini.")
    parser.add_argument("--preflight", action="store_true", help="Run tiny synthetic VJP & parity check (no downloads).")
    parser.add_argument("--mode", choices=("sft", "rft_dpo"), default="sft")
    parser.add_argument("--model", default="lmstudio-community/Inkling-2-Mini-MLX-4bit")
    parser.add_argument("--init-adapter", type=Path, default=None, help="Optional MLX LoRA dir to warm-start from.")
    parser.add_argument("--train-jsonl", type=Path, default=Path("data/synth_o11y/inkling2/train.jsonl"))
    parser.add_argument("--valid-jsonl", type=Path, default=Path("data/synth_o11y/inkling2/valid.jsonl"))
    parser.add_argument("--pairs-jsonl", type=Path, default=Path("data/rft_dpo/dpo_pairs.jsonl"))
    parser.add_argument("--valid-pairs-jsonl", type=Path, default=None)
    parser.add_argument("--sft-jsonl", type=Path, default=None)
    parser.add_argument("--ref-cache", type=Path, default=None)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--sft-weight", type=float, default=0.25)
    parser.add_argument("--sft-every", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/adapters/inkling2-mini-o11y-mlx"))
    parser.add_argument("--summary-json", type=Path, default=Path("artifacts/logs/inkling2-mini-o11y-summary.json"))
    parser.add_argument("--layers", type=str, default="", help="Optional layer range e.g. '6-23' or '0-23'.")
    parser.add_argument("--train-layers", type=str, default="", help="Optional subset of attached layers to optimize in rft_dpo mode (e.g. '18-23').")
    parser.add_argument("--auto-probe-layers", action="store_true", help="Auto-select deepest swap-free range among L12-23 / L15-23 / L18-23.")
    parser.add_argument("--auto-probe-max-seq", action="store_true", help="Auto-select longest swap-free max_seq_length (5120->4096->3584->3072) for train_layers.")
    parser.add_argument("--probe-seq-candidates", type=str, default="5120,4096,3584,3072")
    parser.add_argument("--probe-max-peak-gb", type=float, default=24.5)
    parser.add_argument("--probe-max-step-seconds", type=float, default=90.0)
    parser.add_argument("--modules", type=str, default="q_proj,k_proj,v_proj,o_proj,gate_proj")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--min-lr", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--min-train-loss", type=float, default=None)
    parser.add_argument("--early-stop-window", type=int, default=10)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-seq-length", type=int, default=1536)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--val-samples", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-checkpoint", action="store_true")
    args = parser.parse_args(argv)

    if args.preflight:
        res = run_synthetic_preflight()
        print(json.dumps(res, indent=2))
        return 0

    layer_ids: list[int] | None = None
    if args.layers.strip():
        if "-" in args.layers:
            a, b = args.layers.split("-", 1)
            layer_ids = list(range(int(a), int(b) + 1))
        else:
            layer_ids = [int(x) for x in args.layers.split(",") if x.strip()]

    train_layer_ids: list[int] | None = None
    if args.train_layers.strip():
        if "-" in args.train_layers:
            a, b = args.train_layers.split("-", 1)
            train_layer_ids = list(range(int(a), int(b) + 1))
        else:
            train_layer_ids = [int(x) for x in args.train_layers.split(",") if x.strip()]

    target_modules = tuple(m.strip() for m in args.modules.split(",") if m.strip())
    if args.mode == "rft_dpo":
        summary = train_inkling2_rft_dpo(
            model_id=args.model,
            pairs_jsonl=args.pairs_jsonl,
            output_adapter_dir=args.output_dir,
            summary_json=args.summary_json,
            init_adapter_dir=args.init_adapter,
            valid_pairs_jsonl=args.valid_pairs_jsonl,
            sft_jsonl=args.sft_jsonl,
            ref_cache_path=args.ref_cache,
            layers=layer_ids,
            train_layers=train_layer_ids,
            auto_probe_layers=args.auto_probe_layers,
            auto_probe_max_seq=args.auto_probe_max_seq,
            probe_seq_candidates=tuple(int(x.strip()) for x in args.probe_seq_candidates.split(",") if x.strip()),
            probe_max_peak_gb=args.probe_max_peak_gb,
            probe_max_step_seconds=args.probe_max_step_seconds,
            target_modules=target_modules,
            rank=args.rank,
            alpha=args.alpha,
            lr=args.lr,
            min_lr=args.min_lr if args.min_lr is not None else 3e-6,
            warmup_steps=args.warmup_steps,
            weight_decay=args.weight_decay,
            beta=args.beta,
            sft_weight=args.sft_weight,
            sft_every=args.sft_every,
            min_train_loss=args.min_train_loss,
            early_stop_window=args.early_stop_window,
            steps=args.steps,
            grad_accum=args.grad_accum,
            max_seq_length=args.max_seq_length,
            eval_every=args.eval_every,
            val_samples=args.val_samples,
            seed=args.seed,
            use_checkpoint=not args.no_checkpoint,
        )
    else:
        summary = train_inkling2_lora(
            model_id=args.model,
            train_jsonl=args.train_jsonl,
            valid_jsonl=args.valid_jsonl,
            output_adapter_dir=args.output_dir,
            summary_json=args.summary_json,
            layers=layer_ids,
            target_modules=target_modules,
            rank=args.rank,
            alpha=args.alpha,
            lr=args.lr,
            min_lr=args.min_lr,
            warmup_steps=args.warmup_steps,
            weight_decay=args.weight_decay,
            min_train_loss=args.min_train_loss,
            early_stop_window=args.early_stop_window,
            steps=args.steps,
            grad_accum=args.grad_accum,
            max_seq_length=args.max_seq_length,
            eval_every=args.eval_every,
            val_samples=args.val_samples,
            seed=args.seed,
            use_checkpoint=not args.no_checkpoint,
        )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
