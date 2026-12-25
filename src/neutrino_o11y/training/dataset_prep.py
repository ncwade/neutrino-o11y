"""Convert shared JSONL observability trajectories into mlx-lm training splits.

Features:
- Strict anti-leakage assertion against eval services, task IDs, and custom terms.
- Strict license assertion rejecting any Neutrino-2 / fermion-derived source tags
  (Fermion Community License 1.1 §4.1 compliance).
- Deduplication across user/assistant turns.
- Qwen3.5 chat-template formatting via HuggingFace AutoTokenizer (`messages` + `tools`),
  producing mlx-lm compatible `train.jsonl`, `valid.jsonl`, and `test.jsonl`.
  Supports two output modes:
  - `messages` (default): writes `{"messages": [...], "tools": [...]}` with tool_call
    arguments normalized to dicts when required by HF Jinja templates.
  - `text`: renders full prompt+completion text with `tokenizer.apply_chat_template`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from neutrino_o11y.training.synth_data import FORBIDDEN_EVAL_SERVICES

FORBIDDEN_LICENSE_SOURCES = frozenset(
    {
        "neutrino",
        "neutrino-2",
        "neutrino2",
        "fermion",
        "fermion_n2",
        "neutrino-2-rag",
        "neutrino2_gateway",
    }
)


def normalize_tool_call_args(message: dict[str, Any], args_as_dict: bool = True) -> dict[str, Any]:
    """Return a copy of a message with tool_call arguments normalized for chat templates."""
    msg = dict(message)
    tool_calls = msg.get("tool_calls")
    if not tool_calls:
        return msg
    new_calls = []
    for tc in tool_calls:
        tc_copy = dict(tc)
        fn = dict(tc_copy.get("function", {}))
        raw_args = fn.get("arguments", {})
        if args_as_dict:
            if isinstance(raw_args, str):
                try:
                    parsed = json.loads(raw_args) if raw_args.strip() else {}
                    fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                except json.JSONDecodeError:
                    fn["arguments"] = {"raw": raw_args}
            elif raw_args is None:
                fn["arguments"] = {}
        else:
            if not isinstance(raw_args, str):
                fn["arguments"] = json.dumps(raw_args or {}, separators=(",", ":"))
        tc_copy["function"] = fn
        new_calls.append(tc_copy)
    msg["tool_calls"] = new_calls
    return msg


def assert_clean_license(record: dict[str, Any]) -> None:
    """Block any record originating from Neutrino-2 / Fermion outputs (§4.1)."""
    source = str(record.get("source", "")).lower()
    for banned in FORBIDDEN_LICENSE_SOURCES:
        if banned in source:
            raise ValueError(
                f"LICENSE VIOLATION (Fermion §4.1): record {record.get('id')} has "
                f"forbidden source '{record.get('source')}'. Only clean synthetic data allowed."
            )
    meta = record.get("metadata") or {}
    model_used = str(meta.get("model", "")).lower()
    if "neutrino" in model_used or "fermion" in model_used:
        raise ValueError(
            f"LICENSE VIOLATION (Fermion §4.1): record {record.get('id')} metadata.model "
            f"references '{meta.get('model')}'."
        )


def assert_no_eval_leakage(
    record: dict[str, Any],
    forbidden_terms: set[str] | frozenset[str],
    forbidden_ids: set[str] | frozenset[str] = frozenset(),
) -> None:
    """Verify record does not overlap eval task IDs, services, or metric names."""
    rec_id = str(record.get("id", "")).lower()
    if rec_id in forbidden_ids or rec_id.startswith("eval-"):
        raise ValueError(f"Leakage detected: record id '{record.get('id')}' matches eval task ID.")
    meta = record.get("metadata") or {}
    if str(meta.get("split", "")).lower() == "eval":
        raise ValueError(f"Leakage detected: record '{record.get('id')}' has split=eval.")

    blob = json.dumps(record.get("messages", [])).lower()
    for term in forbidden_terms:
        t = term.strip().lower()
        if not t:
            continue
        pat = rf"(?<![a-z0-9_-]){re.escape(t)}(?![a-z0-9_-])"
        if re.search(pat, blob):
            raise ValueError(
                f"Leakage detected: forbidden eval term '{term}' found in record '{record.get('id')}'."
            )


def _record_fingerprint(record: dict[str, Any]) -> str:
    payload = [
        {
            "role": m.get("role"),
            "content": m.get("content", ""),
            "tool_calls": [
                {
                    "name": tc.get("function", {}).get("name"),
                    "args": tc.get("function", {}).get("arguments"),
                }
                for tc in (m.get("tool_calls") or [])
            ],
        }
        for m in record.get("messages", [])
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def load_and_filter_records(
    input_paths: list[Path],
    forbidden_terms: set[str] | frozenset[str] = FORBIDDEN_EVAL_SERVICES,
    forbidden_ids: set[str] | frozenset[str] = frozenset(),
    require_passed: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Read shared JSONL files, enforce license + anti-leakage, deduplicate."""
    stats = {"read": 0, "skipped_failed": 0, "deduped": 0, "kept": 0}
    seen: set[str] = set()
    kept: list[dict[str, Any]] = []

    for path in input_paths:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                stats["read"] += 1
                rec = json.loads(line)
                assert_clean_license(rec)
                assert_no_eval_leakage(rec, forbidden_terms, forbidden_ids)
                if require_passed and rec.get("passed") is False:
                    stats["skipped_failed"] += 1
                    continue
                fp = _record_fingerprint(rec)
                if fp in seen:
                    stats["deduped"] += 1
                    continue
                seen.add(fp)
                kept.append(rec)

    stats["kept"] = len(kept)
    return kept, stats


def split_records(
    records: list[dict[str, Any]],
    seed: int = 42,
    train_ratio: float = 0.85,
    valid_ratio: float = 0.10,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratified split by task_category into train, valid, and test."""
    rng = random.Random(seed)
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_cat.setdefault(rec.get("task_category", "unknown"), []).append(rec)

    train: list[dict[str, Any]] = []
    valid: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []

    for cat in sorted(by_cat):
        bucket = list(by_cat[cat])
        rng.shuffle(bucket)
        n = len(bucket)
        n_train = max(1, int(round(n * train_ratio)))
        n_valid = max(1, int(round(n * valid_ratio))) if n >= 3 else 0
        if n_train + n_valid >= n and n >= 3:
            n_train = max(1, n - n_valid - 1)
        train.extend(bucket[:n_train])
        valid.extend(bucket[n_train : n_train + n_valid])
        test.extend(bucket[n_train + n_valid :])

    rng.shuffle(train)
    rng.shuffle(valid)
    rng.shuffle(test)
    return train, valid, test


def expand_assistant_turns(record: dict[str, Any], args_as_dict: bool = True) -> list[dict[str, Any]]:
    """Expand a multi-turn trajectory into per-assistant-turn examples.

    mlx_lm's ChatDataset with mask_prompt=True masks everything before messages[-1].
    Expanding each assistant message (tool call OR final response) into its own
    prefix example ensures ALL intermediate tool calls receive loss supervision.
    """
    msgs = [normalize_tool_call_args(m, args_as_dict=args_as_dict) for m in record["messages"]]
    tools = record.get("tools") or []
    expanded: list[dict[str, Any]] = []
    for i, m in enumerate(msgs):
        if m.get("role") != "assistant":
            continue
        item: dict[str, Any] = {"messages": msgs[: i + 1]}
        if tools:
            item["tools"] = tools
        expanded.append(item)
    return expanded


def format_for_mlx(
    record: dict[str, Any],
    tokenizer: Any | None = None,
    mode: str = "messages",
    args_as_dict: bool = True,
) -> dict[str, Any]:
    """Format a trajectory into mlx-lm JSONL record (`messages` or `text`)."""
    msgs = [normalize_tool_call_args(m, args_as_dict=args_as_dict) for m in record["messages"]]
    tools = record.get("tools") or []

    if mode == "text":
        if tokenizer is None:
            raise ValueError("tokenizer is required when mode='text'")
        kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": False}
        if tools:
            kwargs["tools"] = tools
        try:
            rendered = tokenizer.apply_chat_template(msgs, enable_thinking=False, **kwargs)
        except TypeError:
            rendered = tokenizer.apply_chat_template(msgs, **kwargs)
        return {"text": rendered}

    if mode == "messages":
        out: dict[str, Any] = {"messages": msgs}
        if tools:
            out["tools"] = tools
        return out

    raise ValueError(f"Unknown mode: {mode!r} (expected 'messages' or 'text')")


def _write_split(path: Path, items: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item, separators=(",", ":")) + "\n")


def load_eval_terms_file(path: Path | None) -> tuple[set[str], set[str]]:
    """Optional JSON file listing forbidden eval terms and task IDs."""
    if path is None or not path.exists():
        return set(), set()
    data = json.loads(path.read_text(encoding="utf-8"))
    terms = {str(t).strip().lower() for t in data.get("terms", []) if str(t).strip()}
    ids = {str(i).strip().lower() for i in data.get("task_ids", []) if str(i).strip()}
    return terms, ids


def prepare_dataset(
    input_paths: list[Path],
    output_dir: Path,
    tokenizer_name: str | None = None,
    mode: str = "messages",
    expand_turns: bool = True,
    seed: int = 42,
    train_ratio: float = 0.85,
    valid_ratio: float = 0.10,
    extra_forbidden_terms: set[str] | None = None,
    extra_forbidden_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Full preparation pipeline writing train.jsonl, valid.jsonl, test.jsonl + manifest.json."""
    forbidden_terms = set(FORBIDDEN_EVAL_SERVICES)
    if extra_forbidden_terms:
        forbidden_terms.update(t.lower() for t in extra_forbidden_terms)
    forbidden_ids = {i.lower() for i in (extra_forbidden_ids or set())}

    records, filter_stats = load_and_filter_records(
        input_paths=input_paths,
        forbidden_terms=forbidden_terms,
        forbidden_ids=forbidden_ids,
    )
    if not records:
        raise ValueError("No valid training records remained after filtering.")

    tokenizer = None
    template_verified = False
    if tokenizer_name:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=False)
        # Smoke-test the Qwen3.5 chat template on the first record so argument format is verified.
        sample_msgs = [normalize_tool_call_args(m, args_as_dict=True) for m in records[0]["messages"]]
        sample_tools = records[0].get("tools") or None
        try:
            rendered = tokenizer.apply_chat_template(
                sample_msgs,
                tools=sample_tools,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                sample_msgs,
                tools=sample_tools,
                tokenize=False,
                add_generation_prompt=False,
            )
        if not rendered or not isinstance(rendered, str):
            raise RuntimeError(f"Tokenizer {tokenizer_name} failed to render chat template.")
        template_verified = True

    train_raw, valid_raw, test_raw = split_records(
        records, seed=seed, train_ratio=train_ratio, valid_ratio=valid_ratio
    )

    def _convert(bucket: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in bucket:
            if mode == "messages" and expand_turns:
                out.extend(expand_assistant_turns(r, args_as_dict=True))
            else:
                out.append(format_for_mlx(r, tokenizer=tokenizer, mode=mode, args_as_dict=True))
        return out

    train_fmt = _convert(train_raw)
    valid_fmt = _convert(valid_raw)
    test_fmt = _convert(test_raw)
    if expand_turns and mode == "messages":
        rng = random.Random(seed + 1)
        rng.shuffle(train_fmt)
        rng.shuffle(valid_fmt)
        rng.shuffle(test_fmt)

    _write_split(output_dir / "train.jsonl", train_fmt)
    _write_split(output_dir / "valid.jsonl", valid_fmt)
    _write_split(output_dir / "test.jsonl", test_fmt)

    manifest = {
        "output_dir": str(output_dir),
        "mode": mode,
        "expand_turns": expand_turns,
        "tokenizer": tokenizer_name,
        "template_verified": template_verified,
        "filter_stats": filter_stats,
        "trajectory_splits": {
            "train": len(train_raw),
            "valid": len(valid_raw),
            "test": len(test_raw),
        },
        "splits": {
            "train": len(train_fmt),
            "valid": len(valid_fmt),
            "test": len(test_fmt),
        },
        "train_categories": dict(sorted(Counter(r["task_category"] for r in train_raw).items())),
        "valid_categories": dict(sorted(Counter(r["task_category"] for r in valid_raw).items())),
        "test_categories": dict(sorted(Counter(r["task_category"] for r in test_raw).items())),
        "anti_leakage_terms_checked": len(forbidden_terms),
        "anti_leakage_ids_checked": len(forbidden_ids),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare mlx-lm train/valid/test JSONL splits.")
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="Input trajectory JSONL files.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for splits.")
    parser.add_argument("--tokenizer", type=str, default=None, help="HF model/tokenizer ID to verify/render template.")
    parser.add_argument("--mode", choices=["messages", "text"], default="messages")
    parser.add_argument(
        "--no-expand-turns",
        action="store_true",
        help="Disable expanding each assistant turn into its own masked-prompt example.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.85)
    parser.add_argument("--valid-ratio", type=float, default=0.10)
    parser.add_argument("--forbidden-terms", type=str, default="", help="Comma-separated extra forbidden eval terms.")
    parser.add_argument("--forbidden-file", type=Path, default=None, help="JSON file with terms/task_ids.")
    args = parser.parse_args(argv)

    file_terms, file_ids = load_eval_terms_file(args.forbidden_file)
    cli_terms = {t.strip().lower() for t in args.forbidden_terms.split(",") if t.strip()}
    manifest = prepare_dataset(
        input_paths=args.input,
        output_dir=args.output_dir,
        tokenizer_name=args.tokenizer,
        mode=args.mode,
        expand_turns=not args.no_expand_turns,
        seed=args.seed,
        train_ratio=args.train_ratio,
        valid_ratio=args.valid_ratio,
        extra_forbidden_terms=file_terms | cli_terms,
        extra_forbidden_ids=file_ids,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
