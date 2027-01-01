"""Thin OpenAI-compatible HTTP server around mlx-lm for Qwen3.5 benchmarking.

Exposes:
  - GET  /health
  - GET  /v1/models
  - POST /v1/chat/completions

Handles Qwen3 / Qwen3.5 tool-call emission in BOTH formats:
  1. JSON format:
       <tool_call>{"name": "query_prometheus", "arguments": {...}}</tool_call>
  2. XML parameter format (Qwen3.5 / Qwen3-Coder templates):
       <tool_call>
       <function=query_prometheus>
       <parameter=datasourceUid>prom-main</parameter>
       <parameter=expr>up</parameter>
       </function>
       </tool_call>

Also strips leaked `<think>...</think>` blocks from final assistant content while
preserving accurate token usage and latency metadata for the grading harness.
"""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import time
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
XML_FUNC_RE = re.compile(r"<function\s*=\s*([^\s>]+)\s*>(.*?)</function>", re.DOTALL | re.IGNORECASE)
XML_PARAM_RE = re.compile(r"<parameter\s*=\s*([^\s>]+)\s*>(.*?)</parameter>", re.DOTALL | re.IGNORECASE)
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)


def _coerce_param_value(raw: str) -> Any:
    """Coerce XML parameter string into JSON value when appropriate."""
    val = raw.strip()
    if not val:
        return ""
    if val in ("true", "false", "null"):
        return json.loads(val)
    if (val.startswith("{") and val.endswith("}")) or (val.startswith("[") and val.endswith("]")):
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return val
    if re.fullmatch(r"-?\d+", val):
        try:
            return int(val)
        except ValueError:
            return val
    if re.fullmatch(r"-?\d+\.\d+", val):
        try:
            return float(val)
        except ValueError:
            return val
    return val


def _make_tool_call(name: str, arguments: dict[str, Any] | str) -> dict[str, Any]:
    if isinstance(arguments, str):
        args_str = arguments
    else:
        args_str = json.dumps(arguments, separators=(",", ":"))
    return {
        "id": f"call_{uuid.uuid4().hex[:12]}",
        "type": "function",
        "function": {
            "name": name.strip(),
            "arguments": args_str,
        },
    }


def _parse_single_tool_block(block: str) -> list[dict[str, Any]]:
    """Parse one `<tool_call>...</tool_call>` payload (JSON or XML)."""
    stripped = block.strip()
    if not stripped:
        return []

    # 1. XML format: <function=name><parameter=k>v</parameter></function>
    xml_matches = XML_FUNC_RE.findall(stripped)
    if xml_matches:
        parsed_calls: list[dict[str, Any]] = []
        for fn_name, body in xml_matches:
            args: dict[str, Any] = {}
            for p_name, p_val in XML_PARAM_RE.findall(body):
                # Strip single leading/trailing newline added by Qwen templates while preserving inner text
                cleaned = p_val
                if cleaned.startswith("\n"):
                    cleaned = cleaned[1:]
                if cleaned.endswith("\n"):
                    cleaned = cleaned[:-1]
                args[p_name.strip()] = _coerce_param_value(cleaned)
            parsed_calls.append(_make_tool_call(fn_name, args))
        return parsed_calls

    # 2. JSON format (optionally wrapped in markdown fences)
    candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError:
        return []

    items = obj if isinstance(obj, list) else [obj]
    calls: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = item.get("name") or (item.get("function") or {}).get("name")
        if not name:
            continue
        raw_args = item.get("arguments")
        if raw_args is None and isinstance(item.get("function"), dict):
            raw_args = item["function"].get("arguments", {})
        if isinstance(raw_args, str):
            try:
                args_obj = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                args_obj = {}
        elif isinstance(raw_args, dict):
            args_obj = raw_args
        else:
            args_obj = {}
        calls.append(_make_tool_call(str(name), args_obj))
    return calls


def detect_model_arch(model_path: str, arch: str = "auto") -> str:
    """Resolve model architecture (`'qwen'` or `'inkling2'`)."""
    choice = (arch or "auto").strip().lower()
    if choice in ("qwen", "inkling2"):
        return choice
    if choice != "auto":
        raise ValueError(f"Unsupported arch {arch!r}; expected 'auto', 'qwen', or 'inkling2'.")

    p = Path(model_path)
    cfg_file = p / "config.json"
    if cfg_file.is_file():
        try:
            raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw_cfg = {}
        if isinstance(raw_cfg, dict):
            mtype = str(raw_cfg.get("model_type") or "").lower()
            text_cfg = raw_cfg.get("text_config")
            tmtype = str(text_cfg.get("model_type") or "").lower() if isinstance(text_cfg, dict) else ""
            if "inkling2" in mtype or "inkling2" in tmtype:
                return "inkling2"

    low = str(model_path).lower()
    if "inkling2" in low or "inkling-2" in low:
        return "inkling2"
    return "qwen"


def _normalize_openai_tool_calls(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure every OpenAI tool_call encodes `function.arguments` as a JSON string."""
    out: list[dict[str, Any]] = []
    for tc in tool_calls:
        tc_copy = dict(tc)
        fn = dict(tc_copy.get("function") or {})
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            fn["arguments"] = raw_args
        else:
            fn["arguments"] = json.dumps(raw_args if raw_args is not None else {}, separators=(",", ":"))
        tc_copy["function"] = fn
        out.append(tc_copy)
    return out


def parse_model_output(
    raw_text: str,
    strip_thinking: bool = True,
    arch: str = "qwen",
) -> tuple[str, list[dict[str, Any]]]:
    """Split raw Qwen3.5 or Inkling-2 completion into cleaned text and OpenAI tool_calls."""
    if arch == "inkling2":
        from neutrino_o11y.training.rft_dpo import parse_inkling2_output

        parsed = parse_inkling2_output(raw_text)
        content = str(parsed.get("content") or "")
        if not strip_thinking and parsed.get("reasoning_content"):
            content = f"<think>{parsed['reasoning_content']}</think>\n{content}".strip()
        tool_calls = _normalize_openai_tool_calls(list(parsed.get("tool_calls") or []))
        return content, tool_calls

    text = raw_text
    if strip_thinking:
        text = THINK_BLOCK_RE.sub("", text)
        # Only strip unclosed <think> if there are no visible answer tags after it
        if "<think>" in text and "<tool_call>" not in text:
            text = UNCLOSED_THINK_RE.sub("", text)

    tool_calls = []
    for block in TOOL_CALL_BLOCK_RE.findall(text):
        tool_calls.extend(_parse_single_tool_block(block))

    cleaned = TOOL_CALL_BLOCK_RE.sub("", text).strip()
    # Strip trailing special tokens if tokenizer left them behind
    for tok in ("<|im_end|>", "<|endoftext|>"):
        if cleaned.endswith(tok):
            cleaned = cleaned[: -len(tok)].rstrip()
    return cleaned, tool_calls


def normalize_messages_for_template(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI tool_call arguments JSON strings into dicts for HF Jinja chat templates."""
    out: list[dict[str, Any]] = []
    for m in messages:
        msg = dict(m)
        if msg.get("tool_calls"):
            new_tcs = []
            for tc in msg["tool_calls"]:
                tc_copy = dict(tc)
                fn = dict(tc_copy.get("function", {}))
                raw_args = fn.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        parsed = json.loads(raw_args) if raw_args.strip() else {}
                        fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                    except json.JSONDecodeError:
                        fn["arguments"] = {}
                elif raw_args is None:
                    fn["arguments"] = {}
                tc_copy["function"] = fn
                new_tcs.append(tc_copy)
            msg["tool_calls"] = new_tcs
        # Ensure content is string (not None) for templates that iterate/concatenate content
        if msg.get("content") is None:
            msg["content"] = ""
        out.append(msg)
    return out


def longest_common_prefix_len(a: list[int], b: list[int]) -> int:
    """Return length of the longest common token prefix between `a` and `b`."""
    lim = min(len(a), len(b))
    i = 0
    while i < lim and a[i] == b[i]:
        i += 1
    return i


def plan_prefix_cache_step(
    cached_tokens: list[int],
    prompt_ids: list[int],
    can_trim: bool = True,
) -> tuple[int, int]:
    """Compute `(lcp_reuse, trim_count)` for exact KV prefix caching.

    Always leaves at least 1 token of `prompt_ids` to feed into `stream_generate`
    so logits for the next generated token are produced cleanly.
    """
    if not cached_tokens or len(prompt_ids) <= 1:
        return 0, 0
    raw_lcp = longest_common_prefix_len(cached_tokens, prompt_ids)
    lcp = min(raw_lcp, len(prompt_ids) - 1)
    if lcp <= 0:
        return 0, 0
    if lcp == len(cached_tokens):
        return lcp, 0
    if can_trim:
        return lcp, len(cached_tokens) - lcp
    return 0, 0


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str | None = None
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    max_tokens: int = Field(default=1024, ge=1, le=16384)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    stream: bool = False


def prompt_cache_offset(prompt_cache: Any) -> int | None:
    """Return sequence offset from Qwen `KVCache` or Inkling-2 `CacheList` entries."""
    if not prompt_cache:
        return None
    entry = prompt_cache[0]
    offset = getattr(entry, "offset", None)
    if offset is not None:
        return int(offset)
    caches = getattr(entry, "caches", None)
    if caches:
        sub_offset = getattr(caches[0], "offset", None)
        if sub_offset is not None:
            return int(sub_offset)
    return None


def _collect_mx_arrays(obj: Any, out: list[Any]) -> None:
    if obj is None:
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_mx_arrays(item, out)
        return
    if isinstance(obj, dict):
        for item in obj.values():
            _collect_mx_arrays(item, out)
        return
    if hasattr(obj, "nbytes") and hasattr(obj, "shape"):
        out.append(obj)


def _eval_cache_states(cache: Any) -> None:
    import mlx.core as mx

    arrays: list[Any] = []
    for entry in cache or ():
        _collect_mx_arrays(getattr(entry, "state", None), arrays)
    if arrays:
        mx.eval(*arrays)


def _clone_cache_tree(obj: Any) -> tuple[Any, int]:
    """Deep-clone nested cache state so subsequent in-place KV updates cannot corrupt snapshots."""
    import mlx.core as mx

    if obj is None:
        return None, 0
    if isinstance(obj, list):
        items = []
        total = 0
        for x in obj:
            cx, nb = _clone_cache_tree(x)
            items.append(cx)
            total += nb
        return items, total
    if isinstance(obj, tuple):
        items = []
        total = 0
        for x in obj:
            cx, nb = _clone_cache_tree(x)
            items.append(cx)
            total += nb
        return tuple(items), total
    if isinstance(obj, dict):
        out: dict[Any, Any] = {}
        total = 0
        for k, v in obj.items():
            cv, nb = _clone_cache_tree(v)
            out[k] = cv
            total += nb
        return out, total
    if hasattr(obj, "nbytes") and hasattr(obj, "shape"):
        # Allocate an independent backing buffer (AttentionSinkKVCache mutates self.keys in place).
        cloned = mx.copy(obj) if hasattr(mx, "copy") else (obj + mx.zeros((), dtype=obj.dtype))
        return cloned, int(cloned.nbytes)
    return obj, 0


def snapshot_inkling2_cache(
    cache: Any,
    *,
    max_snapshot_bytes: int = 1536 * 1024 * 1024,
) -> tuple[list[dict[str, Any]] | None, int]:
    """Take a detached snapshot of an Inkling-2 `CacheList` list if within `max_snapshot_bytes`."""
    import mlx.core as mx

    if not cache:
        return None, 0
    snaps: list[dict[str, Any]] = []
    total_bytes = 0
    cloned_arrays: list[Any] = []
    for entry in cache:
        if not hasattr(entry, "prefix_cache_snapshot"):
            return None, 0
        raw_snap = entry.prefix_cache_snapshot()
        state_clone, nb = _clone_cache_tree(raw_snap["state"])
        total_bytes += nb
        if max_snapshot_bytes > 0 and total_bytes > max_snapshot_bytes:
            return None, total_bytes
        _collect_mx_arrays(state_clone, cloned_arrays)
        snaps.append({"state": state_clone, "meta_state": raw_snap["meta_state"]})
    if cloned_arrays:
        mx.eval(*cloned_arrays)
    return snaps, total_bytes


def restore_inkling2_cache(cache: Any, snapshots: list[dict[str, Any]]) -> bool:
    """Restore detached snapshot dicts into a fresh Inkling-2 cache (cloning so snapshot stays reusable)."""
    import mlx.core as mx

    if not cache or len(cache) != len(snapshots):
        return False
    restored_arrays: list[Any] = []
    for entry, snap in zip(cache, snapshots):
        state_copy, _ = _clone_cache_tree(snap["state"])
        _collect_mx_arrays(state_copy, restored_arrays)
        entry.prefix_cache_restore({"state": state_copy, "meta_state": snap["meta_state"]})
    if restored_arrays:
        mx.eval(*restored_arrays)
    return True


def chunked_prefill_inkling2(
    model: Any,
    cache: Any,
    token_ids: list[int],
    *,
    prefill_step_size: int = 256,
) -> int:
    """Prefill `token_ids` in bounded chunks with `skip_logits=True` to avoid OOM/logit spikes."""
    import mlx.core as mx

    if not token_ids:
        return 0
    step = max(1, int(prefill_step_size))
    chunks = 0
    for start in range(0, len(token_ids), step):
        chunk = token_ids[start : start + step]
        model(mx.array([chunk], dtype=mx.int32), cache=cache, skip_logits=True)
        _eval_cache_states(cache)
        mx.clear_cache()
        chunks += 1
    return chunks


def sample_next_token_mlx(logits_2d: Any, sampler: Any) -> int:
    """Sample a single token ID from `[1, vocab]` float32 logits using an mlx_lm sampler."""
    import mlx.core as mx

    logprobs = logits_2d - mx.logsumexp(logits_2d, axis=-1, keepdims=True)
    return int(sampler(logprobs).item())


class MLXBackend:
    """Lazy-loading wrapper around mlx_lm (Qwen) and mlx_vlm (Inkling-2 text-only) with KV prefix caching."""

    def __init__(
        self,
        model_path: str,
        adapter_path: str | None = None,
        model_id: str | None = None,
        enable_thinking: bool = False,
        kv_prefix_cache: bool = True,
        arch: str = "auto",
        adapter_scale: float | None = None,
        reasoning_effort: str | None = None,
        prefill_step_size: int = 256,
        max_snapshot_bytes: int = 1536 * 1024 * 1024,
    ) -> None:
        self.model_path = model_path
        self.adapter_path = adapter_path
        self.model_id = model_id or model_path
        self.enable_thinking = enable_thinking
        self.kv_prefix_cache = kv_prefix_cache
        self.arch = detect_model_arch(model_path, arch=arch)
        self.adapter_scale = float(adapter_scale) if adapter_scale is not None else None
        self.reasoning_effort = reasoning_effort
        self.prefill_step_size = max(1, int(prefill_step_size))
        self.max_snapshot_bytes = max(0, int(max_snapshot_bytes))
        self._resolved_adapter_scale: float | None = self.adapter_scale
        self._model: Any = None
        self._tokenizer: Any = None
        self._prompt_cache: Any = None
        self._cached_tokens: list[int] = []
        self._prompt_snapshot: list[dict[str, Any]] | None = None
        self._prompt_snapshot_tokens: list[int] = []
        self._max_position_embeddings: int | None = None
        self._stop_token_ids: set[int] = set()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-worker")
        self._lock = asyncio.Lock()

    def run_on_worker(self, fn: Any, *args: Any) -> Any:
        """Execute MLX work synchronously on the dedicated single worker thread."""
        return self._executor.submit(fn, *args).result()

    def _read_max_position_embeddings(self, model_dir: str | None = None) -> int | None:
        args = getattr(self._model, "args", None) or getattr(self._model, "config", None)
        for attr in ("max_position_embeddings", "model_max_length"):
            val = getattr(args, attr, None)
            if isinstance(val, int) and val > 0:
                return val
        if model_dir:
            cfg_file = Path(model_dir) / "config.json"
            if cfg_file.is_file():
                try:
                    raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    raw_cfg = {}
                text_cfg = raw_cfg.get("text_config") if isinstance(raw_cfg, dict) else None
                for holder in (text_cfg, raw_cfg):
                    if isinstance(holder, dict):
                        for key in ("max_position_embeddings", "model_max_length"):
                            val = holder.get(key)
                            if isinstance(val, int) and val > 0:
                                return val
        return None

    def _load_inkling2_adapter(self) -> None:
        from neutrino_o11y.training.inkling2_lora import (
            ALL_FADAPT_MODULES,
            attach_fadapt_lora,
            load_mlx_lora_weights,
        )
        from neutrino_o11y.training.rft_dpo import _set_lora_scale

        assert self.adapter_path is not None
        ap = Path(self.adapter_path)
        cfg_path = (ap / "adapter_config.json") if ap.is_dir() else (ap.parent / "adapter_config.json")
        cfg: dict[str, Any] = {}
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        lp = cfg.get("lora_parameters") if isinstance(cfg.get("lora_parameters"), dict) else {}
        rank = int(lp.get("rank", 32))
        keys = tuple(lp.get("keys") or ALL_FADAPT_MODULES)
        layers = cfg.get("layers")
        if self.adapter_scale is not None:
            eff_scale = self.adapter_scale
        elif lp.get("scale") is not None:
            eff_scale = float(lp["scale"])
        elif lp.get("alpha") is not None:
            eff_scale = float(lp["alpha"]) / float(rank)
        else:
            eff_scale = 1.0
        if eff_scale <= 0.0:
            raise ValueError(f"adapter_scale must be > 0, got {eff_scale}")
        eff_alpha = eff_scale * float(rank)
        attach_fadapt_lora(
            self._model,
            layer_ids=list(layers) if isinstance(layers, list) else None,
            target_modules=keys,
            rank=rank,
            alpha=eff_alpha,
        )
        load_mlx_lora_weights(self._model, ap, strict=True)
        _set_lora_scale(self._model, eff_scale)
        self._resolved_adapter_scale = eff_scale

    def load(self) -> None:
        if self._model is not None:
            return
        import mlx.core as mx

        if self.arch == "inkling2":
            from neutrino_o11y.training.inkling2_lora import load_inkling2_text_only

            lm, tokenizer, meta = load_inkling2_text_only(self.model_path)
            self._model = lm
            self._tokenizer = tokenizer
            if self.adapter_path:
                self._load_inkling2_adapter()
            self._model.eval()
            mx.eval(self._model.parameters())

            stop_ids: set[int] = set()
            eos_id = getattr(self._tokenizer, "eos_token_id", None)
            if isinstance(eos_id, int):
                stop_ids.add(eos_id)
            elif isinstance(eos_id, (list, tuple)):
                stop_ids.update(int(x) for x in eos_id if isinstance(x, int))
            unk_id = getattr(self._tokenizer, "unk_token_id", None)
            for tok in ("<|content_model_end_sampling|>",):
                tid = self._tokenizer.convert_tokens_to_ids(tok)
                if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                    stop_ids.add(tid)
            self._stop_token_ids = stop_ids
            self._max_position_embeddings = self._read_max_position_embeddings(meta.get("model_dir"))
            self.reset_cache()
            return

        from mlx_lm import load as mlx_load

        if self.adapter_path:
            self._model, self._tokenizer = mlx_load(self.model_path, adapter_path=self.adapter_path)
        else:
            self._model, self._tokenizer = mlx_load(self.model_path)
        mx.eval(self._model.parameters())
        self._max_position_embeddings = self._read_max_position_embeddings()
        self.reset_cache()

    def reset_cache(self) -> None:
        """Clear the retained KV prefix cache and prompt-end snapshot."""
        self._prompt_cache = None
        self._cached_tokens = []
        self._prompt_snapshot = None
        self._prompt_snapshot_tokens = []

    def render_prompt(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> str:
        norm_msgs = normalize_messages_for_template(messages)
        kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if tools:
            kwargs["tools"] = tools
        if self.reasoning_effort is not None:
            kwargs["reasoning_effort"] = self.reasoning_effort
        try:
            return self._tokenizer.apply_chat_template(
                norm_msgs,
                enable_thinking=self.enable_thinking,
                **kwargs,
            )
        except TypeError:
            return self._tokenizer.apply_chat_template(norm_msgs, **kwargs)

    def _generate_inkling2_sync(
        self,
        prompt_ids: list[int],
        eff_max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> dict[str, Any]:
        import mlx.core as mx
        from mlx_lm.sample_utils import make_sampler

        sampler = make_sampler(temp=temperature, top_p=top_p)
        lcp = 0
        if self.kv_prefix_cache:
            # Inkling-2 CacheList wraps ArraysCache(4), which is non-trimmable:
            # 1) Try exact full-sequence append (`prompt + generated[:-1]`).
            lcp, _ = plan_prefix_cache_step(self._cached_tokens, prompt_ids, can_trim=False)
            if lcp > 0 and self._prompt_cache is not None:
                cache_arg = self._prompt_cache
                feed_ids = prompt_ids[lcp:]
            else:
                # 2) Fall back to prompt-end snapshot taken BEFORE assistant thinking/decode
                #    so Turn k+1 reuses Turn k's full prompt even when client strips thinking!
                snap_len = len(self._prompt_snapshot_tokens)
                can_restore = (
                    self._prompt_snapshot is not None
                    and 0 < snap_len < len(prompt_ids)
                    and prompt_ids[:snap_len] == self._prompt_snapshot_tokens
                )
                self._prompt_cache = None
                mx.clear_cache()
                fresh_cache = self._model.make_cache()
                if can_restore and restore_inkling2_cache(fresh_cache, self._prompt_snapshot):
                    off = prompt_cache_offset(fresh_cache)
                    if off is None or off == snap_len:
                        self._prompt_cache = fresh_cache
                        cache_arg = fresh_cache
                        lcp = snap_len
                        feed_ids = prompt_ids[lcp:]
                    else:
                        self._prompt_snapshot = None
                        self._prompt_snapshot_tokens = []
                        fresh_cache = self._model.make_cache()
                        self._prompt_cache = fresh_cache
                        cache_arg = fresh_cache
                        lcp = 0
                        feed_ids = prompt_ids
                else:
                    self._prompt_snapshot = None
                    self._prompt_snapshot_tokens = []
                    self._prompt_cache = fresh_cache
                    cache_arg = fresh_cache
                    lcp = 0
                    feed_ids = prompt_ids
        else:
            feed_ids = prompt_ids
            cache_arg = self._model.make_cache()

        t0 = time.monotonic()
        generated_ids: list[int] = []
        try:
            # Chunked prefill with skip_logits=True over feed_ids[:-1] keeps logit RAM tiny
            # (`[1, 1, vocab]` vs `[1, 12k, vocab]`) and bounds peak activation memory.
            if len(feed_ids) > 1:
                chunked_prefill_inkling2(
                    self._model,
                    cache_arg,
                    feed_ids[:-1],
                    prefill_step_size=self.prefill_step_size,
                )
            if self.kv_prefix_cache and len(prompt_ids) > 1:
                # Release previous snapshot first so at most 1 snapshot is ever resident.
                self._prompt_snapshot = None
                self._prompt_snapshot_tokens = []
                snap_len = len(prompt_ids) - 1
                off = prompt_cache_offset(cache_arg)
                if off is None or off == snap_len:
                    snaps, _ = snapshot_inkling2_cache(
                        cache_arg,
                        max_snapshot_bytes=self.max_snapshot_bytes,
                    )
                    if snaps is not None:
                        self._prompt_snapshot = snaps
                        self._prompt_snapshot_tokens = list(prompt_ids[:snap_len])
            out = self._model(mx.array([feed_ids[-1:]], dtype=mx.int32), cache=cache_arg)
            logits = out.logits[:, -1, :].astype(mx.float32)
            for step_idx in range(eff_max_tokens):
                next_tok = sample_next_token_mlx(logits, sampler)
                generated_ids.append(next_tok)
                if next_tok in self._stop_token_ids or step_idx + 1 >= eff_max_tokens:
                    break
                out = self._model(mx.array([[next_tok]], dtype=mx.int32), cache=cache_arg)
                logits = out.logits[:, -1, :].astype(mx.float32)
        except Exception:
            self.reset_cache()
            mx.clear_cache()
            raise

        elapsed = time.monotonic() - t0
        raw_output = self._tokenizer.decode(generated_ids, skip_special_tokens=False)

        if self.kv_prefix_cache and self._prompt_cache is not None:
            # Final sampled token was not forwarded through the model.
            fed_tokens = prompt_ids + (generated_ids[:-1] if generated_ids else [])
            offset = prompt_cache_offset(self._prompt_cache)
            if offset is not None and offset != len(fed_tokens):
                self.reset_cache()
            else:
                self._cached_tokens = fed_tokens
        else:
            del cache_arg
            mx.clear_cache()

        return {
            "raw_output": raw_output,
            "prompt_tokens": len(prompt_ids),
            "cached_tokens": lcp,
            "completion_tokens": len(generated_ids),
            "elapsed_seconds": elapsed,
        }

    def generate_sync(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> dict[str, Any]:
        self.load()
        prompt = self.render_prompt(messages, tools)
        prompt_ids = list(self._tokenizer.encode(prompt, add_special_tokens=False))
        prompt_tokens = len(prompt_ids)

        eff_max_tokens = int(max_tokens)
        if self._max_position_embeddings is not None:
            if prompt_tokens >= self._max_position_embeddings:
                raise ValueError(
                    f"context_length_exceeded: prompt length {prompt_tokens} >= max_position_embeddings {self._max_position_embeddings}"
                )
            eff_max_tokens = min(eff_max_tokens, max(1, self._max_position_embeddings - prompt_tokens))

        if self.arch == "inkling2":
            return self._generate_inkling2_sync(
                prompt_ids=prompt_ids,
                eff_max_tokens=eff_max_tokens,
                temperature=temperature,
                top_p=top_p,
            )

        from mlx_lm import stream_generate
        from mlx_lm.models.cache import can_trim_prompt_cache, make_prompt_cache, trim_prompt_cache
        from mlx_lm.sample_utils import make_sampler

        sampler = make_sampler(temp=temperature, top_p=top_p)

        lcp = 0
        if self.kv_prefix_cache:
            can_trim = (self._prompt_cache is not None) and bool(can_trim_prompt_cache(self._prompt_cache))
            lcp, trim_n = plan_prefix_cache_step(self._cached_tokens, prompt_ids, can_trim=can_trim)
            if lcp == 0 or self._prompt_cache is None:
                self._prompt_cache = make_prompt_cache(self._model)
                lcp = 0
            elif trim_n > 0:
                trim_prompt_cache(self._prompt_cache, trim_n)
            feed_ids = prompt_ids[lcp:]
            cache_arg = self._prompt_cache
        else:
            feed_ids = prompt_ids
            cache_arg = None

        t0 = time.monotonic()
        chunks: list[str] = []
        generated_ids: list[int] = []
        try:
            for resp in stream_generate(
                self._model,
                self._tokenizer,
                prompt=feed_ids,
                max_tokens=eff_max_tokens,
                sampler=sampler,
                prompt_cache=cache_arg,
            ):
                chunks.append(resp.text)
                tok_id = getattr(resp, "token", None)
                if tok_id is not None:
                    generated_ids.append(int(tok_id))
        except Exception:
            self.reset_cache()
            raise

        elapsed = time.monotonic() - t0
        raw_output = "".join(chunks)

        if self.kv_prefix_cache and self._prompt_cache is not None:
            # Verify offset parity so retained tokens never drift from actual KV cache length
            new_tokens = prompt_ids + generated_ids
            offset = prompt_cache_offset(self._prompt_cache)
            if offset is not None and offset != len(new_tokens):
                # Safe reset rather than serving stale KV state on next turn
                self.reset_cache()
            else:
                self._cached_tokens = new_tokens

        completion_tokens = len(generated_ids) if generated_ids else len(self._tokenizer.encode(raw_output, add_special_tokens=False))
        return {
            "raw_output": raw_output,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": lcp,
            "completion_tokens": completion_tokens,
            "elapsed_seconds": elapsed,
        }


def create_app(backend: MLXBackend | Any) -> FastAPI:
    app = FastAPI(title="neutrino-o11y MLX OpenAI Server", version="0.1.0")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": backend.model_id,
            "model_path": getattr(backend, "model_path", backend.model_id),
            "arch": getattr(backend, "arch", "qwen"),
            "adapter_path": getattr(backend, "adapter_path", None),
            "adapter_scale": getattr(backend, "_resolved_adapter_scale", getattr(backend, "adapter_scale", None)),
            "loaded": getattr(backend, "_model", None) is not None,
            "kv_prefix_cache": bool(getattr(backend, "kv_prefix_cache", False)),
            "cached_tokens": len(getattr(backend, "_cached_tokens", ()) or ()),
            "snapshot_tokens": len(getattr(backend, "_prompt_snapshot_tokens", ()) or ()),
            "prefill_step_size": getattr(backend, "prefill_step_size", None),
            "max_position_embeddings": getattr(backend, "_max_position_embeddings", None),
        }

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": backend.model_id,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "neutrino-o11y-mlx",
                }
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest) -> JSONResponse:
        if req.stream:
            raise HTTPException(status_code=400, detail="Streaming is not supported by this benchmark server.")
        lock = getattr(backend, "_lock", None)
        executor = getattr(backend, "_executor", None)
        try:
            if lock is not None:
                async with lock:
                    if executor is not None:
                        loop = asyncio.get_running_loop()
                        gen = await loop.run_in_executor(
                            executor,
                            backend.generate_sync,
                            req.messages,
                            req.tools,
                            req.max_tokens,
                            req.temperature,
                            req.top_p,
                        )
                    else:
                        gen = await asyncio.to_thread(
                            backend.generate_sync,
                            req.messages,
                            req.tools,
                            req.max_tokens,
                            req.temperature,
                            req.top_p,
                        )
            else:
                gen = backend.generate_sync(
                    req.messages,
                    req.tools,
                    req.max_tokens,
                    req.temperature,
                    req.top_p,
                )
        except ValueError as exc:
            msg = str(exc)
            if "context_length_exceeded" in msg:
                return JSONResponse(
                    status_code=400,
                    content={"error": {"message": msg, "type": "invalid_request_error", "code": "context_length_exceeded"}},
                )
            raise HTTPException(status_code=400, detail=msg) from exc

        content, tool_calls = parse_model_output(
            gen["raw_output"],
            arch=str(getattr(backend, "arch", "qwen")),
        )
        message: dict[str, Any] = {"role": "assistant", "content": content or ("" if not tool_calls else None)}
        finish_reason = "stop"
        if tool_calls:
            message["tool_calls"] = tool_calls
            finish_reason = "tool_calls"

        prompt_toks = int(gen["prompt_tokens"])
        cached_toks = int(gen.get("cached_tokens", 0))
        comp_toks = int(gen["completion_tokens"])
        elapsed = float(gen.get("elapsed_seconds", 0.0))

        payload = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.model or backend.model_id,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_toks,
                "completion_tokens": comp_toks,
                "total_tokens": prompt_toks + comp_toks,
                "prompt_tokens_details": {
                    "cached_tokens": cached_toks,
                },
            },
            "timings": {
                "elapsed_seconds": round(elapsed, 4),
                "tokens_per_second": round(comp_toks / max(elapsed, 1e-6), 2),
                "cached_tokens": cached_toks,
            },
        }
        return JSONResponse(payload)

    return app


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    parser = argparse.ArgumentParser(description="Serve an MLX model with OpenAI-compatible tool calling.")
    parser.add_argument("--model", required=True, help="HF repo ID or local path to fused MLX checkpoint.")
    parser.add_argument("--adapter-path", default=None, help="Optional LoRA adapter directory.")
    parser.add_argument("--adapter-scale", type=float, default=None, help="Optional explicit LoRA scale override (e.g. 0.25 for Inkling-2 s=0.25 parity).")
    parser.add_argument("--arch", choices=("auto", "qwen", "inkling2"), default="auto", help="Model architecture backend (auto-detected from config.json/path).")
    parser.add_argument("--kv-prefix-cache", action=argparse.BooleanOptionalAction, default=True, help="Enable exact KV prefix caching across turns.")
    parser.add_argument("--prefill-step-size", type=int, default=256, help="Chunk size for Inkling-2 prefill (skip_logits=True on intermediate chunks).")
    parser.add_argument("--max-snapshot-mb", type=int, default=1536, help="Max Inkling-2 prompt-end snapshot size in MiB for Turn-2+ KV reuse.")
    parser.add_argument("--model-id", default=None, help="Model ID reported on /v1/models.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--reasoning-effort", default=None, help="Optional Inkling-2 reasoning_effort template arg (e.g. none, low, medium, high; default None matches rft_dpo training).")
    parser.add_argument("--preload", action="store_true", help="Load model weights before serving.")
    args = parser.parse_args(argv)

    backend = MLXBackend(
        model_path=args.model,
        adapter_path=args.adapter_path,
        model_id=args.model_id or args.model,
        enable_thinking=args.enable_thinking,
        kv_prefix_cache=args.kv_prefix_cache,
        arch=args.arch,
        adapter_scale=args.adapter_scale,
        reasoning_effort=args.reasoning_effort,
        prefill_step_size=args.prefill_step_size,
        max_snapshot_bytes=max(0, args.max_snapshot_mb) * 1024 * 1024,
    )
    if args.preload:
        backend.run_on_worker(backend.load)
    app = create_app(backend)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
