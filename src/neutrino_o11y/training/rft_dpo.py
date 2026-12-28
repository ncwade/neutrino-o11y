"""On-policy multi-turn RFT + DPO rollout collector and dataset builder.

Runs ONLY Apache-2.0 `Inkling-2-Mini-MLX-4bit` (+ Apache-2.0-derived LoRA, e.g.
`artifacts/adapters/inkling2-mini-o11y-v3-mlx`) against `ProceduralO11yEnv`.

CRITICAL LICENSE RULE (Fermion Community License 1.1 §4.1):
NEVER collect rollouts or training targets from Neutrino-2 outputs.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
import uuid
from pathlib import Path
from typing import Any

from neutrino_o11y.training.dataset_prep import assert_clean_license, normalize_tool_call_args
from neutrino_o11y.training.real_world_data import is_contaminated


def _normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize tool_call args to dicts and content=None to empty string for Jinja templates."""
    out: list[dict[str, Any]] = []
    for m in messages:
        nm = normalize_tool_call_args(m, args_as_dict=True)
        if nm.get("content") is None:
            nm["content"] = ""
        out.append(nm)
    return out

# Inkling-2 chat template special token patterns
_THINKING_RE = re.compile(
    r"<\|message_model\|>[^<]*<\|content_thinking\|>(.*?)<\|end_message\|>",
    re.DOTALL,
)
_UNCLOSED_THINKING_RE = re.compile(
    r"<\|message_model\|>[^<]*<\|content_thinking\|>(.*)$",
    re.DOTALL,
)
_TOOL_INVOKE_RE = re.compile(
    r"<\|message_model\|>([^<]*)<\|content_invoke_tool_json\|>(.*?)(?:<\|end_message\|>|$)",
    re.DOTALL,
)
_TEXT_BLOCK_RE = re.compile(
    r"<\|message_model\|>[^<]*<\|content_text\|>(.*?)(?:<\|end_message\|>|$)",
    re.DOTALL,
)
_STOP_TOKENS = ("<|content_model_end_sampling|>",)
_SPECIAL_STRIP = (
    "<|content_model_end_sampling|>",
    "<|end_message|>",
    "<|message_model|>",
    "<|content_text|>",
)

DEFAULT_TEMPERATURES = (0.2, 0.7, 0.9)
CATEGORY_MAX_TURNS: dict[str, int] = {
    "dashboard_extend": 8,
    "multi_signal_rca": 8,
}


def max_turns_for_category(category: str, default: int = 6) -> int:
    """Return turn budget for a given procedural task category."""
    return int(CATEGORY_MAX_TURNS.get(str(category), default))


def parse_category_weights(raw: str) -> dict[str, float]:
    """Parse `'cat1=0.35,cat2=0.25,...'` into positive normalized category weights."""
    weights: dict[str, float] = {}
    for part in raw.split(","):
        item = part.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid category weight entry {item!r}; expected 'category=weight'.")
        k, v = item.split("=", 1)
        name = k.strip()
        val = float(v.strip())
        if not name or val <= 0.0:
            raise ValueError(f"Category weight must be positive for {name!r}, got {val}.")
        weights[name] = val
    if not weights:
        raise ValueError("At least one category weight must be provided.")
    total = sum(weights.values())
    return {k: v / total for k, v in weights.items()}


def interleave_tasks_weighted(
    raw_tasks: list[Any],
    weights: dict[str, float] | None = None,
    *,
    exclude_task_ids: set[str] | frozenset[str] = frozenset(),
    reverse_within_category: bool = False,
) -> list[Any]:
    """Deterministically interleave tasks across categories (round-robin or smooth weighted).

    When `weights` is provided, uses stride/deficit scheduling (`taken[c] / w[c]`)
    so ANY prefix stopped at a wall-clock cap matches the target category mix closely.
    Optionally skips `exclude_task_ids` (e.g. Round-1 rollout tasks) and reverses
    within-category order so newly appended task variants run first.
    """
    by_cat: dict[str, list[Any]] = {}
    for t in raw_tasks:
        tid = str(getattr(t, "task_id", getattr(t, "id", "")))
        if exclude_task_ids and tid in exclude_task_ids:
            continue
        by_cat.setdefault(str(getattr(t, "category", "unknown")), []).append(t)
    if reverse_within_category:
        for lst in by_cat.values():
            lst.reverse()

    if not weights:
        out: list[Any] = []
        max_bucket = max((len(v) for v in by_cat.values()), default=0)
        for bi in range(max_bucket):
            for cat_name in sorted(by_cat.keys()):
                if bi < len(by_cat[cat_name]):
                    out.append(by_cat[cat_name][bi])
        return out

    norm_w = {c: float(weights.get(c, 0.0)) for c in by_cat}
    # Fall back to uniform tiny positive weight for any unlisted category
    pos_vals = [v for v in norm_w.values() if v > 0.0]
    fallback = (sum(pos_vals) / len(pos_vals)) if pos_vals else 1.0
    eff_w = {c: (v if v > 0.0 else fallback) for c, v in norm_w.items()}

    cursors = {c: 0 for c in by_cat}
    out = []
    total = sum(len(v) for v in by_cat.values())
    for _ in range(total):
        candidates = [c for c, lst in by_cat.items() if cursors[c] < len(lst)]
        if not candidates:
            break
        pick = min(candidates, key=lambda c: (cursors[c] / eff_w[c], -eff_w[c], c))
        out.append(by_cat[pick][cursors[pick]])
        cursors[pick] += 1
    return out


def _assert_apache_base_model(model_id: str) -> None:
    low = str(model_id).lower()
    if "neutrino" in low or "fermion" in low:
        raise ValueError(
            f"LICENSE VIOLATION (Fermion Community License 1.1 §4.1): "
            f"RFT+DPO rollouts must use Apache-2.0 Inkling-2-Mini, not {model_id!r}."
        )


def apply_gateway_compactors(
    content: str,
    *,
    compact_prom: bool | None = None,
    compact_loki: bool | None = None,
    compact_tempo: bool | None = None,
    compact_dashboard: bool | None = None,
) -> str:
    """Pass a tool output string through gateway compactors using Wave 6 `ProxyConfig()` defaults.

    By default mirrors `ProxyConfig()` (`compact_prom_ranges=True`, others `False` ->
    native Loki/Tempo/Dashboard JSON) so train-time tool outputs match live inference 100%.
    """
    if not isinstance(content, str) or not content:
        return content
    from neutrino_o11y.gateway import proxy as gw_proxy

    cfg = gw_proxy.ProxyConfig()
    enabled = (
        ("compact_prometheus_tool_content", cfg.compact_prom_ranges if compact_prom is None else compact_prom),
        ("compact_loki_tool_content", getattr(cfg, "compact_loki", False) if compact_loki is None else compact_loki),
        ("compact_tempo_tool_content", getattr(cfg, "compact_tempo", False) if compact_tempo is None else compact_tempo),
        (
            "compact_dashboard_tool_content",
            getattr(cfg, "compact_dashboard", False) if compact_dashboard is None else compact_dashboard,
        ),
    )
    out = content
    for fn_name, is_on in enabled:
        if not is_on:
            continue
        fn = getattr(gw_proxy, fn_name, None)
        if callable(fn):
            out = fn(out)
    return out


def parse_inkling2_output(raw_text: str) -> dict[str, Any]:
    """Parse raw Inkling-2-Mini generated tokens into an OpenAI assistant message."""
    text = raw_text
    for tok in _STOP_TOKENS:
        idx = text.find(tok)
        if idx >= 0:
            text = text[:idx]

    reasoning_parts = [m.strip() for m in _THINKING_RE.findall(text) if m.strip()]
    # Catch unclosed <|content_thinking|> truncated at max_new_tokens so it never leaks into visible content
    text_no_closed_think = _THINKING_RE.sub("", text)
    unclosed_m = _UNCLOSED_THINKING_RE.search(text_no_closed_think)
    if unclosed_m and "<|content_invoke_tool_json|>" not in unclosed_m.group(1):
        tail = unclosed_m.group(1).strip()
        if tail:
            reasoning_parts.append(tail)
        text_no_think = text_no_closed_think[: unclosed_m.start()]
    else:
        text_no_think = text_no_closed_think

    tool_calls: list[dict[str, Any]] = []
    for header_name, payload_str in _TOOL_INVOKE_RE.findall(text_no_think):
        cleaned = payload_str.strip()
        try:
            obj = json.loads(cleaned)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        fn_name = str(obj.get("name") or header_name.strip()).strip()
        if not fn_name:
            continue
        raw_args = obj.get("args")
        if raw_args is None:
            raw_args = obj.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                parsed_args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                parsed_args = {}
        elif isinstance(raw_args, dict):
            parsed_args = raw_args
        else:
            parsed_args = {}
        tool_calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {
                    "name": fn_name,
                    "arguments": parsed_args,
                },
            }
        )

    text_blocks = [m.strip() for m in _TEXT_BLOCK_RE.findall(text_no_think) if m.strip()]
    if text_blocks:
        visible = "\n".join(text_blocks)
    else:
        stripped = _TOOL_INVOKE_RE.sub("", text_no_think)
        for tok in _SPECIAL_STRIP:
            stripped = stripped.replace(tok, "")
        visible = stripped.strip()

    msg: dict[str, Any] = {"role": "assistant", "content": visible}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    if reasoning_parts:
        msg["reasoning_content"] = "\n".join(reasoning_parts)
    return msg


def _canonical_assistant_key(msg: dict[str, Any]) -> str:
    """Deterministic comparable signature for an assistant turn."""
    content = (msg.get("content") or "").strip()
    tcs = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                pass
        tcs.append({"name": fn.get("name"), "arguments": args})
    return json.dumps({"content": content, "tool_calls": tcs}, sort_keys=True, separators=(",", ":"))


def _expand_assistant_prefixes(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    source: str,
    task_category: str,
    record_id: str,
    metadata: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Expand a multi-turn trajectory into per-assistant-turn training examples."""
    norm_msgs = _normalize_messages(messages)
    out: list[dict[str, Any]] = []
    for i, msg in enumerate(norm_msgs):
        if msg.get("role") != "assistant":
            continue
        if not (msg.get("content") or "").strip() and not msg.get("tool_calls"):
            continue
        out.append(
            {
                "id": f"{record_id}#t{i}",
                "source": source,
                "task_category": task_category,
                "tools": tools,
                "messages": norm_msgs[: i + 1],
                "passed": True,
                "metadata": dict(metadata or {}),
            }
        )
    return out


def extract_dpo_turn_pair(
    chosen_messages: list[dict[str, Any]],
    rejected_messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    task_id: str,
    category: str,
    chosen_source: str,
    pair_index: int = 0,
    rejected_reason: list[str] | None = None,
) -> dict[str, Any] | None:
    """Extract a sharp `(chosen, rejected)` DPO example pair from two trajectories.

    Prefers the **first diverging assistant turn** where both trajectories share
    the exact same prefix (clean apples-to-apples preference). If trajectories
    diverge before sharing an assistant prefix, falls back to pairing their final
    assistant turns.
    """
    c_norm = _normalize_messages(chosen_messages)
    r_norm = _normalize_messages(rejected_messages)

    c_ast_idx = [i for i, m in enumerate(c_norm) if m.get("role") == "assistant"]
    r_ast_idx = [i for i, m in enumerate(r_norm) if m.get("role") == "assistant"]
    if not c_ast_idx or not r_ast_idx:
        return None

    chosen_slice: list[dict[str, Any]] | None = None
    rejected_slice: list[dict[str, Any]] | None = None
    alignment = "final_turn"

    # Try matching first diverging assistant turn with identical prior prefix
    for ci, ri in zip(c_ast_idx, r_ast_idx):
        if ci != ri:
            break
        if _canonical_assistant_key(c_norm[ci]) != _canonical_assistant_key(r_norm[ri]):
            if _prefixes_equal(c_norm[:ci], r_norm[:ri]):
                chosen_slice = c_norm[: ci + 1]
                rejected_slice = r_norm[: ri + 1]
                alignment = f"shared_prefix_turn_{ci}"
            break

    if chosen_slice is None or rejected_slice is None:
        chosen_slice = c_norm[: c_ast_idx[-1] + 1]
        rejected_slice = r_norm[: r_ast_idx[-1] + 1]

    if _canonical_assistant_key(chosen_slice[-1]) == _canonical_assistant_key(rejected_slice[-1]):
        return None

    suffix = f"-p{pair_index}" if pair_index > 0 else ""
    return {
        "id": f"dpo-{task_id}-{chosen_source}{suffix}",
        "task_id": task_id,
        "task_category": category,
        "alignment": alignment,
        "chosen_source": chosen_source,
        "rejected_failed_checks": list(rejected_reason or []),
        "chosen": {
            "id": f"{task_id}-chosen",
            "source": f"rft_dpo_{chosen_source}",
            "task_category": category,
            "tools": tools,
            "messages": chosen_slice,
            "passed": True,
        },
        "rejected": {
            "id": f"{task_id}-rejected",
            "source": "rft_dpo_on_policy_fail",
            "task_category": category,
            "tools": tools,
            "messages": rejected_slice,
            "passed": False,
        },
    }


def _prefixes_equal(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> bool:
    if len(a) != len(b):
        return False
    for ma, mb in zip(a, b):
        if ma.get("role") != mb.get("role"):
            return False
        if ma.get("role") == "assistant":
            if _canonical_assistant_key(ma) != _canonical_assistant_key(mb):
                return False
        else:
            if (ma.get("content") or "") != (mb.get("content") or ""):
                return False
    return True


def load_clean_replay(
    replay_jsonl: Path,
    *,
    ratio: float = 0.30,
    n_primary: int = 100,
    seed: int = 42,
    o11y_bench_phrases: set[str] | frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    """Load clean, license-verified v3/Hermes replay records matching target fraction."""
    if not replay_jsonl.exists() or ratio <= 0.0 or n_primary <= 0:
        return []
    target_n = max(1, round(n_primary * ratio / max(1e-6, 1.0 - ratio)))
    candidates: list[dict[str, Any]] = []
    phrases = o11y_bench_phrases if o11y_bench_phrases is not None else frozenset()
    with replay_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            assert_clean_license(rec)
            if is_contaminated(rec, o11y_bench_phrases=phrases) is not None:
                continue
            if not rec.get("messages") or rec["messages"][-1].get("role") != "assistant":
                continue
            rec["messages"] = _normalize_messages(rec["messages"])
            candidates.append(rec)

    rng = random.Random(seed)
    rng.shuffle(candidates)
    return candidates[:target_n]


def build_rft_dpo_datasets(
    rollout_records: list[dict[str, Any]],
    *,
    replay_records: list[dict[str, Any]] | None = None,
    max_pairs_per_task: int = 2,
    max_oracle_fraction: float = 0.35,
    prioritize_train_categories: tuple[str, ...] = ("dashboard_extend",),
    val_fraction: float = 0.12,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build `(train_pairs, valid_pairs, rft_sft_examples, stats)` from graded rollouts.

    Prefers on-policy `(pass, fail)` preference pairs (up to `max_pairs_per_task`
    distinct failing turns per task). Oracle-fallback pairs are limited to at most
    1 per all-fail task and capped across the dataset at `max_oracle_fraction`
    (round-robin by category) whenever on-policy pairs exist.

    Each element of `rollout_records` has:
        {
            "task_id": str,
            "category": str,
            "tools": list[dict],
            "oracle_messages": list[dict],
            "rollouts": [
                {"temperature": float, "messages": list[dict], "passed": bool,
                 "score": float, "failed_checks": list[str]},
                ...
            ],
        }
    """
    on_policy_pool: list[dict[str, Any]] = []
    oracle_pool: list[dict[str, Any]] = []
    sft_primary: list[dict[str, Any]] = []
    cat_stats: dict[str, dict[str, int]] = {}
    total_tasks = 0
    tasks_any_pass = 0
    tasks_t0_pass = 0
    total_rollouts = 0
    passed_rollouts = 0
    on_policy_sft_trajs = 0
    oracle_sft_trajs = 0

    for rec in rollout_records:
        total_tasks += 1
        task_id = str(rec["task_id"])
        category = str(rec.get("category", "unknown"))
        tools = list(rec.get("tools") or [])
        oracle_msgs = list(rec.get("oracle_messages") or [])
        rollouts = list(rec.get("rollouts") or [])

        cs = cat_stats.setdefault(
            category,
            {"tasks": 0, "rollouts": 0, "rollouts_passed": 0, "any_pass": 0, "t0_pass": 0, "dpo_pairs": 0},
        )
        cs["tasks"] += 1

        passing = [r for r in rollouts if r.get("passed")]
        failing = [r for r in rollouts if not r.get("passed")]
        total_rollouts += len(rollouts)
        passed_rollouts += len(passing)
        cs["rollouts"] += len(rollouts)
        cs["rollouts_passed"] += len(passing)
        if rollouts and rollouts[0].get("passed"):
            tasks_t0_pass += 1
            cs["t0_pass"] += 1
        if passing:
            tasks_any_pass += 1
            cs["any_pass"] += 1

        # 1. RFT SFT pool: keep passing rollouts (up to 2 diverse passes), else oracle fallback
        if passing:
            passing_sorted = sorted(
                passing,
                key=lambda r: (-float(r.get("score", 1.0)), len(r.get("messages") or [])),
            )
            for p_idx, p_ro in enumerate(passing_sorted[:2]):
                sft_primary.extend(
                    _expand_assistant_prefixes(
                        p_ro["messages"],
                        tools,
                        source="rft_on_policy_pass",
                        task_category=category,
                        record_id=f"{task_id}-pass{p_idx}",
                        metadata={"temperature": p_ro.get("temperature"), "score": p_ro.get("score", 1.0)},
                    )
                )
                on_policy_sft_trajs += 1
        elif oracle_msgs:
            sft_primary.extend(
                _expand_assistant_prefixes(
                    oracle_msgs,
                    tools,
                    source="rft_oracle_fallback",
                    task_category=category,
                    record_id=f"{task_id}-oracle",
                    metadata={"score": 1.0},
                )
            )
            oracle_sft_trajs += 1

        # 2. DPO pairs: up to `max_pairs_per_task` distinct on-policy fails, or 1 oracle fallback
        if failing:
            if passing:
                chosen_ro = sorted(
                    passing,
                    key=lambda r: (-float(r.get("score", 1.0)), len(r.get("messages") or [])),
                )[0]
                chosen_msgs = chosen_ro["messages"]
                chosen_source = "on_policy_pass"
                limit_pairs = max(1, int(max_pairs_per_task))
            elif oracle_msgs:
                chosen_msgs = oracle_msgs
                chosen_source = "oracle_fallback"
                limit_pairs = 1
            else:
                continue

            # Hardest negatives first (highest partial score), deduplicated by rejected assistant turn
            sorted_fails = sorted(
                failing,
                key=lambda r: (-float(r.get("score", 0.0)), len(r.get("messages") or [])),
            )
            seen_rej_keys: set[str] = set()
            emitted_for_task = 0
            for f_ro in sorted_fails:
                if emitted_for_task >= limit_pairs:
                    break
                pair = extract_dpo_turn_pair(
                    chosen_msgs,
                    f_ro["messages"],
                    tools,
                    task_id=task_id,
                    category=category,
                    chosen_source=chosen_source,
                    pair_index=emitted_for_task,
                    rejected_reason=f_ro.get("failed_checks") or [],
                )
                if pair is None:
                    continue
                rej_key = _canonical_assistant_key(pair["rejected"]["messages"][-1])
                if rej_key in seen_rej_keys:
                    continue
                seen_rej_keys.add(rej_key)
                if chosen_source == "on_policy_pass":
                    on_policy_pool.append(pair)
                else:
                    oracle_pool.append(pair)
                emitted_for_task += 1

    # Cap oracle-fallback pairs to <= `max_oracle_fraction` whenever on-policy pairs exist
    rng = random.Random(seed)
    oracle_raw_count = len(oracle_pool)
    oracle_dropped = 0
    oracle_cap_applied = False
    if on_policy_pool and 0.0 <= max_oracle_fraction < 1.0:
        max_oracle = math.floor(len(on_policy_pool) * max_oracle_fraction / max(1e-6, 1.0 - max_oracle_fraction))
        if len(oracle_pool) > max_oracle:
            oracle_cap_applied = True
            oracle_dropped = len(oracle_pool) - max_oracle
            # Round-robin pick across categories so every failing category retains representation
            o_by_cat: dict[str, list[dict[str, Any]]] = {}
            for p in oracle_pool:
                o_by_cat.setdefault(p["task_category"], []).append(p)
            for items in o_by_cat.values():
                rng.shuffle(items)
            kept_oracle: list[dict[str, Any]] = []
            cat_keys = sorted(o_by_cat.keys())
            depth = 0
            while len(kept_oracle) < max_oracle:
                added_any = False
                for ck in cat_keys:
                    if depth < len(o_by_cat[ck]) and len(kept_oracle) < max_oracle:
                        kept_oracle.append(o_by_cat[ck][depth])
                        added_any = True
                if not added_any:
                    break
                depth += 1
            oracle_pool = kept_oracle

    dpo_pairs = list(on_policy_pool) + list(oracle_pool)
    for p in dpo_pairs:
        cat_stats[p["task_category"]]["dpo_pairs"] += 1
    on_policy_pairs = len(on_policy_pool)
    oracle_pairs = len(oracle_pool)
    oracle_fraction = oracle_pairs / len(dpo_pairs) if dpo_pairs else 0.0

    # Shuffle & split DPO pairs deterministically with category balance;
    # keep prioritized categories (e.g. dashboard_extend) in train when count < 6 (hold out at most 1 when >= 6).
    prio_set = set(prioritize_train_categories)
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for p in dpo_pairs:
        by_cat.setdefault(p["task_category"], []).append(p)
    train_pairs: list[dict[str, Any]] = []
    valid_pairs: list[dict[str, Any]] = []
    for cat_name, cat_items in by_cat.items():
        rng.shuffle(cat_items)
        if cat_name in prio_set:
            if len(cat_items) >= 6 and val_fraction > 0:
                valid_pairs.append(cat_items[0])
                train_pairs.extend(cat_items[1:])
            else:
                train_pairs.extend(cat_items)
        elif len(cat_items) >= 4 and val_fraction > 0:
            n_val = max(1, round(len(cat_items) * val_fraction))
            valid_pairs.extend(cat_items[:n_val])
            train_pairs.extend(cat_items[n_val:])
        else:
            train_pairs.extend(cat_items)
    rng.shuffle(train_pairs)
    rng.shuffle(valid_pairs)

    dpo_train_by_cat: dict[str, int] = {}
    for p in train_pairs:
        c = str(p["task_category"])
        dpo_train_by_cat[c] = dpo_train_by_cat.get(c, 0) + 1
    dpo_valid_by_cat: dict[str, int] = {}
    for p in valid_pairs:
        c = str(p["task_category"])
        dpo_valid_by_cat[c] = dpo_valid_by_cat.get(c, 0) + 1

    replay = list(replay_records or [])
    rft_sft = list(sft_primary) + replay
    rng.shuffle(rft_sft)

    overall_rollout_rate = (passed_rollouts / total_rollouts) if total_rollouts else 0.0
    per_cat_rates = {
        cat: {
            **s,
            "rollout_pass_rate": round(s["rollouts_passed"] / max(1, s["rollouts"]), 4),
            "pass_at_1": round(s["t0_pass"] / max(1, s["tasks"]), 4),
            "pass_at_k": round(s["any_pass"] / max(1, s["tasks"]), 4),
        }
        for cat, s in sorted(cat_stats.items())
    }
    stats = {
        "total_tasks": total_tasks,
        "total_rollouts": total_rollouts,
        "passed_rollouts": passed_rollouts,
        "overall_rollout_pass_rate": round(overall_rollout_rate, 4),
        "pass_at_1": round(tasks_t0_pass / max(1, total_tasks), 4),
        "pass_at_k": round(tasks_any_pass / max(1, total_tasks), 4),
        "dpo_pairs_total": len(dpo_pairs),
        "dpo_train_pairs": len(train_pairs),
        "dpo_valid_pairs": len(valid_pairs),
        "dpo_train_by_category": dict(sorted(dpo_train_by_cat.items())),
        "dpo_valid_by_category": dict(sorted(dpo_valid_by_cat.items())),
        "dpo_on_policy_pairs": on_policy_pairs,
        "dpo_oracle_pairs": oracle_pairs,
        "dpo_oracle_pairs_raw": oracle_raw_count,
        "dpo_oracle_pairs_dropped_for_cap": oracle_dropped,
        "dpo_oracle_cap_applied": oracle_cap_applied,
        "dpo_max_oracle_fraction": float(max_oracle_fraction),
        "dpo_oracle_fraction": round(oracle_fraction, 4),
        "sft_examples_total": len(rft_sft),
        "sft_primary_examples": len(sft_primary),
        "sft_replay_examples": len(replay),
        "sft_replay_fraction": round(len(replay) / max(1, len(rft_sft)), 4),
        "sft_on_policy_trajs": on_policy_sft_trajs,
        "sft_oracle_trajs": oracle_sft_trajs,
        "per_category": per_cat_rates,
        "replan_flags": {
            "all_zero_pass": (total_rollouts > 0 and passed_rollouts == 0),
            "above_95_pass": (total_rollouts > 0 and overall_rollout_rate > 0.95),
            "below_40_dpo_pairs": (len(dpo_pairs) < 40),
        },
    }
    return train_pairs, valid_pairs, rft_sft, stats


def _generate_one_turn_mlx(
    lm: Any,
    tokenizer: Any,
    prompt_ids: list[int],
    *,
    cache: Any | None = None,
    cached_ids: list[int] | None = None,
    max_new_tokens: int = 768,
    temperature: float = 0.2,
    stop_token_id: int | None = None,
) -> tuple[str, list[int]]:
    """Fast KV-cached single-turn generation with optional cross-turn prefix reuse."""
    import mlx.core as mx

    reuse = (
        cache is not None
        and cached_ids is not None
        and len(cached_ids) > 0
        and len(prompt_ids) >= len(cached_ids)
        and prompt_ids[: len(cached_ids)] == cached_ids
    )
    if reuse:
        delta_ids = prompt_ids[len(cached_ids) :]
        if delta_ids:
            out = lm(mx.array([delta_ids], dtype=mx.int32), cache=cache)
            logits = out.logits[0, -1, :].astype(mx.float32)
        else:
            # Should not normally happen (tool output is always appended), fall back safely
            cache = lm.make_cache()
            out = lm(mx.array([prompt_ids], dtype=mx.int32), cache=cache)
            logits = out.logits[0, -1, :].astype(mx.float32)
    else:
        if cache is None:
            cache = lm.make_cache()
        out = lm(mx.array([prompt_ids], dtype=mx.int32), cache=cache)
        logits = out.logits[0, -1, :].astype(mx.float32)

    generated: list[int] = []
    eos_id = getattr(tokenizer, "eos_token_id", None)
    stop_ids = {i for i in (stop_token_id, eos_id) if i is not None}

    for _ in range(max_new_tokens):
        if temperature <= 0.0:
            next_tok = int(mx.argmax(logits, axis=-1).item())
        else:
            scaled = logits / float(temperature)
            next_tok = int(mx.random.categorical(scaled).item())
        generated.append(next_tok)
        if next_tok in stop_ids:
            break
        out = lm(mx.array([[next_tok]], dtype=mx.int32), cache=cache)
        logits = out.logits[0, -1, :].astype(mx.float32)

    # Return text and exact token IDs fed into `cache` (excluding the final sampled token that was never forwarded)
    fed_ids = list(prompt_ids) + (generated[:-1] if generated else [])
    return tokenizer.decode(generated, skip_special_tokens=False), fed_ids


def _run_episode_mlx(
    lm: Any,
    tokenizer: Any,
    task: Any,
    *,
    temperature: float,
    max_turns: int = 6,
    max_new_tokens: int = 640,
    max_prompt_tokens: int = 4096,
    stop_token_id: int | None = None,
) -> dict[str, Any]:
    """Run one multi-turn episode against a `ProceduralTask` with KV prefix reuse."""
    import mlx.core as mx

    session = task.reset()
    tools = list(task.openai_tools)
    messages: list[dict[str, Any]] = list(getattr(task, "initial_messages", None) or [])
    if not messages:
        sys_prompt = getattr(task, "system_prompt", "You are a concise observability SRE assistant.")
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": task.prompt},
        ]

    cache = lm.make_cache()
    cached_ids: list[int] = []
    last_tc_sig: str | None = None
    repeat_tc_count = 0

    for _ in range(max_turns):
        norm_msgs = _normalize_messages(messages)
        prompt_text = tokenizer.apply_chat_template(
            norm_msgs,
            tools=tools or None,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        if len(prompt_ids) > max_prompt_tokens:
            break
        raw_out, cached_ids = _generate_one_turn_mlx(
            lm,
            tokenizer,
            prompt_ids,
            cache=cache,
            cached_ids=cached_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            stop_token_id=stop_token_id,
        )
        assistant_msg = parse_inkling2_output(raw_out)
        messages.append(assistant_msg)
        tool_calls = assistant_msg.get("tool_calls") or []
        if not tool_calls:
            break
        tc_sig = json.dumps(
            [{"n": (tc.get("function") or {}).get("name"), "a": (tc.get("function") or {}).get("arguments")} for tc in tool_calls],
            sort_keys=True,
        )
        if tc_sig == last_tc_sig:
            repeat_tc_count += 1
            if repeat_tc_count >= 2:
                break
        else:
            last_tc_sig = tc_sig
            repeat_tc_count = 0

        for tc in tool_calls:
            fn = tc.get("function") or {}
            fn_name = str(fn.get("name") or "")
            fn_args = fn.get("arguments") or {}
            if isinstance(fn_args, str):
                try:
                    fn_args = json.loads(fn_args) if fn_args.strip() else {}
                except json.JSONDecodeError:
                    fn_args = {}
            try:
                raw_tool_res = session.call_tool(fn_name, fn_args)
            except Exception as exc:  # pragma: no cover - defensive runtime guard
                raw_tool_res = json.dumps({"error": str(exc)})
            compacted = apply_gateway_compactors(str(raw_tool_res))
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.get("id", ""),
                    "name": fn_name,
                    "content": compacted,
                }
            )

    del cache
    mx.clear_cache()

    grade = task.grade(messages, session)
    return {
        "temperature": float(temperature),
        "messages": _normalize_messages(messages),
        "passed": bool(grade.passed),
        "score": float(grade.score),
        "failed_checks": list(getattr(grade, "failed_checks", []) or []),
    }


def _set_lora_scale(lm: Any, scale: float) -> None:
    from neutrino_o11y.training.inkling2_lora import ALL_FADAPT_MODULES, ATTN_LORA_MODULES

    s = float(scale)
    for layer in lm.model.layers:
        for mod_name in ALL_FADAPT_MODULES:
            if mod_name in ATTN_LORA_MODULES:
                m = getattr(layer.self_attn, mod_name, None)
            elif mod_name == "mlp_gate":
                m = layer.mlp.get("gate_lora")
            else:
                m = layer.get("mlp_resid_lora")
            if m is not None and hasattr(m, "scale"):
                m.scale = s


def collect_rollouts(
    *,
    model_id: str,
    init_adapter_dir: Path | None,
    output_dir: Path,
    replay_jsonl: Path | None = None,
    n_per_category: int | None = 30,
    category_weights: dict[str, float] | None = None,
    exclude_rollouts_jsonl: Path | None = None,
    reverse_within_category: bool = False,
    temperatures: tuple[float, ...] = DEFAULT_TEMPERATURES,
    rollout_lora_scale: float = 0.50,
    seed: int = 2026,
    max_minutes: float = 60.0,
    max_turns: int = 6,
    max_new_tokens: int = 640,
    replay_ratio: float = 0.30,
    max_pairs_per_task: int = 2,
    max_oracle_fraction: float = 0.35,
    resume: bool = True,
) -> dict[str, Any]:
    """Collect on-policy Inkling-2-Mini rollouts on `ProceduralO11yEnv` and write datasets."""
    _assert_apache_base_model(model_id)
    import mlx.core as mx

    from neutrino_o11y.grading.procedural_env import generate_procedural_tasks
    from neutrino_o11y.training.inkling2_lora import (
        ALL_FADAPT_MODULES,
        attach_fadapt_lora,
        load_inkling2_text_only,
        load_mlx_lora_weights,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    rollouts_path = output_dir / "rollouts.jsonl"

    completed: dict[str, dict[str, Any]] = {}
    if resume and rollouts_path.exists():
        with rollouts_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                completed[str(rec["task_id"])] = rec
        print(f"Resumed {len(completed)} already-collected tasks from {rollouts_path}", flush=True)

    exclude_ids: set[str] = set()
    if exclude_rollouts_jsonl is not None and exclude_rollouts_jsonl.exists():
        with exclude_rollouts_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                exclude_ids.add(str(json.loads(line)["task_id"]))

    if n_per_category is None:
        raw_tasks = generate_procedural_tasks(seed=seed)
    else:
        raw_tasks = generate_procedural_tasks(seed=seed, n_per_category=n_per_category)
    tasks = interleave_tasks_weighted(
        raw_tasks,
        weights=category_weights,
        exclude_task_ids=exclude_ids,
        reverse_within_category=reverse_within_category,
    )
    cat_counts: dict[str, int] = {}
    for t in tasks:
        cn = str(getattr(t, "category", "unknown"))
        cat_counts[cn] = cat_counts.get(cn, 0) + 1
    print(
        f"Loaded {len(tasks)} interleaved procedural tasks "
        f"(seed={seed}, excluded={len(exclude_ids)}, reverse={reverse_within_category}, "
        f"counts={dict(sorted(cat_counts.items()))}, weights={category_weights})",
        flush=True,
    )

    t0 = time.monotonic()
    deadline = t0 + max_minutes * 60.0

    mx.reset_peak_memory()
    lm, tokenizer, load_meta = load_inkling2_text_only(model_id)
    print(f"Loaded {model_id}: {json.dumps(load_meta)}", flush=True)

    if init_adapter_dir is not None:
        attach_fadapt_lora(lm, target_modules=ALL_FADAPT_MODULES, rank=32, alpha=64.0)
        load_meta_adapter = load_mlx_lora_weights(lm, init_adapter_dir, strict=True)
        _set_lora_scale(lm, rollout_lora_scale)
        print(
            f"Loaded LoRA {load_meta_adapter['adapter_file']} ({load_meta_adapter['loaded_tensors']} tensors, "
            f"rollout_lora_scale={rollout_lora_scale})",
            flush=True,
        )
    lm.eval()

    stop_token_id = tokenizer.convert_tokens_to_ids("<|content_model_end_sampling|>")
    if stop_token_id == tokenizer.unk_token_id:
        stop_token_id = None

    records: list[dict[str, Any]] = list(completed.values())
    with rollouts_path.open("a", encoding="utf-8") as fh:
        for idx, task in enumerate(tasks, start=1):
            tid = str(getattr(task, "task_id", getattr(task, "id", f"task-{idx}")))
            if tid in completed:
                continue
            if time.monotonic() >= deadline:
                print(f"Wall-clock cap ({max_minutes}m) reached at task {idx}/{len(tasks)}; stopping cleanly.", flush=True)
                break
            cat = str(getattr(task, "category", "unknown"))
            oracle_msgs = _normalize_messages(task.oracle_trajectory())
            task_rollouts: list[dict[str, Any]] = []
            cat_max_turns = max_turns_for_category(cat, default=max_turns)
            for temp in temperatures:
                ro = _run_episode_mlx(
                    lm,
                    tokenizer,
                    task,
                    temperature=temp,
                    max_turns=cat_max_turns,
                    max_new_tokens=max_new_tokens,
                    stop_token_id=stop_token_id,
                )
                task_rollouts.append(ro)

            rec = {
                "task_id": tid,
                "category": cat,
                "tools": list(task.openai_tools),
                "oracle_messages": oracle_msgs,
                "rollouts": task_rollouts,
            }
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            records.append(rec)
            completed[tid] = rec
            if idx <= 3 or idx % 10 == 0 or idx == len(tasks):
                n_pass = sum(1 for r in task_rollouts if r["passed"])
                elapsed = round(time.monotonic() - t0, 1)
                print(
                    f"[{idx:3d}/{len(tasks)}] {tid} ({cat}) pass={n_pass}/{len(task_rollouts)} "
                    f"elapsed={elapsed}s peak_mem={mx.get_peak_memory()/1024**3:.2f}GB",
                    flush=True,
                )

    del lm
    mx.clear_cache()

    train_pairs, valid_pairs, sft_primary_only, base_stats = build_rft_dpo_datasets(
        records,
        replay_records=[],
        max_pairs_per_task=max_pairs_per_task,
        max_oracle_fraction=max_oracle_fraction,
        seed=seed,
    )
    replay_records: list[dict[str, Any]] = []
    if replay_jsonl is not None and replay_jsonl.exists() and replay_ratio > 0.0:
        from neutrino_o11y.training.real_world_data import load_o11y_bench_phrases

        bl_path = Path("data/real_world_o11y/o11y_bench_blocklist.json")
        phrases = load_o11y_bench_phrases(bl_path) if bl_path.exists() else frozenset()
        replay_records = load_clean_replay(
            replay_jsonl,
            ratio=replay_ratio,
            n_primary=max(1, len(sft_primary_only)),
            seed=seed,
            o11y_bench_phrases=phrases,
        )

    train_pairs, valid_pairs, rft_sft, stats = build_rft_dpo_datasets(
        records,
        replay_records=replay_records,
        max_pairs_per_task=max_pairs_per_task,
        max_oracle_fraction=max_oracle_fraction,
        seed=seed,
    )
    stats["elapsed_seconds"] = round(time.monotonic() - t0, 2)
    stats["peak_mem_gb"] = round(mx.get_peak_memory() / (1024**3), 3)

    for fname, items in (
        ("dpo_pairs.jsonl", train_pairs),
        ("dpo_valid_pairs.jsonl", valid_pairs),
        ("rft_sft.jsonl", rft_sft),
    ):
        p = output_dir / fname
        with p.open("w", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps(item) + "\n")

    (output_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect Apache-2.0 Inkling-2-Mini RFT+DPO rollouts.")
    parser.add_argument("--model", default="lmstudio-community/Inkling-2-Mini-MLX-4bit")
    parser.add_argument("--init-adapter", type=Path, default=Path("artifacts/adapters/inkling2-mini-o11y-v3-mlx"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/rft_dpo"))
    parser.add_argument("--replay-jsonl", type=Path, default=Path("data/real_world_o11y_v3/prepared/train.jsonl"))
    parser.add_argument("--n-per-category", type=int, default=None, help="If omitted, uses ProceduralO11yEnv's default per-category counts.")
    parser.add_argument(
        "--category-weights",
        type=str,
        default="",
        help="Optional weighted interleaving e.g. 'dashboard_extend=0.35,logql_aggregate=0.25,multi_signal_rca=0.20,promql_query=0.10,tempo_trace_ms=0.10'.",
    )
    parser.add_argument("--exclude-rollouts", type=Path, default=None, help="Optional prior rollouts.jsonl whose task_ids should be excluded for fresh coverage.")
    parser.add_argument("--reverse-within-category", action="store_true", help="Run newly appended high-index tasks within each category first.")
    parser.add_argument("--temperatures", type=str, default="0.2,0.7,0.9")
    parser.add_argument("--rollout-lora-scale", type=float, default=0.50)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-minutes", "--time-limit-min", dest="max_minutes", type=float, default=180.0)
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--max-new-tokens", type=int, default=640)
    parser.add_argument("--replay-ratio", type=float, default=0.30)
    parser.add_argument("--max-pairs-per-task", type=int, default=2)
    parser.add_argument("--max-oracle-fraction", type=float, default=0.35)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)

    temps = tuple(float(x.strip()) for x in args.temperatures.split(",") if x.strip())
    cat_weights = parse_category_weights(args.category_weights) if args.category_weights.strip() else None
    stats = collect_rollouts(
        model_id=args.model,
        init_adapter_dir=args.init_adapter,
        output_dir=args.output_dir,
        replay_jsonl=args.replay_jsonl,
        n_per_category=args.n_per_category,
        category_weights=cat_weights,
        exclude_rollouts_jsonl=args.exclude_rollouts,
        reverse_within_category=args.reverse_within_category,
        temperatures=temps,
        rollout_lora_scale=args.rollout_lora_scale,
        seed=args.seed,
        max_minutes=args.max_minutes,
        max_turns=args.max_turns,
        max_new_tokens=args.max_new_tokens,
        replay_ratio=args.replay_ratio,
        max_pairs_per_task=args.max_pairs_per_task,
        max_oracle_fraction=args.max_oracle_fraction,
        resume=not args.no_resume,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
