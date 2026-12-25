"""Response & tool-call normalizer for small local models behind OpenAI /v1/chat/completions."""

from __future__ import annotations

import copy
import json
import re
import uuid
from typing import Any

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def strip_thinking(text: str, *, strip_unclosed: bool = True) -> str:
    """Strip leaked <think>...</think> reasoning blocks from assistant text."""
    if not text:
        return text
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if strip_unclosed and "<think>" in cleaned.lower():
        # Only strip unclosed <think> if doing so leaves either empty string or non-empty text before it.
        before = _UNCLOSED_THINK_RE.sub("", cleaned).strip()
        if before:
            cleaned = before
        else:
            # Avoid silently deleting the entire answer if the model forgot </think> around it.
            cleaned = re.sub(r"</?think>", "", cleaned, flags=re.IGNORECASE)
    # Clean stray closing tags.
    cleaned = re.sub(r"</think>", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def repair_json_string(raw: str) -> Any:
    """Parse JSON tolerating markdown fences, trailing commas, and double-encoded JSON strings."""
    if not isinstance(raw, str):
        return raw

    candidate = raw.strip()
    if not candidate:
        return {}

    # Unwrap markdown code fences if present.
    fence_match = _FENCED_JSON_RE.fullmatch(candidate)
    if fence_match:
        candidate = fence_match.group(1).strip()

    for attempt in (candidate, _TRAILING_COMMA_RE.sub(r"\1", candidate)):
        try:
            parsed = json.loads(attempt)
            # Handle double-encoded JSON object/array strings (e.g. '"{\"expr\": \"up\"}"').
            if isinstance(parsed, str):
                inner = parsed.strip()
                if (inner.startswith("{") and inner.endswith("}")) or (
                    inner.startswith("[") and inner.endswith("]")
                ):
                    try:
                        return json.loads(_TRAILING_COMMA_RE.sub(r"\1", inner))
                    except json.JSONDecodeError:
                        return parsed
            return parsed
        except json.JSONDecodeError:
            continue

    # Last resort: extract first {...} object substring if surrounded by chatter.
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end > start:
        sub = _TRAILING_COMMA_RE.sub(r"\1", candidate[start : end + 1])
        try:
            return json.loads(sub)
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not repair JSON string: {raw[:120]!r}")


def _unwrap_stringified_nested(value: Any, *, depth: int = 0) -> Any:
    """Recursively decode nested JSON strings inside tool-call argument dicts."""
    if depth > 4:
        return value
    if isinstance(value, dict):
        return {k: _unwrap_stringified_nested(v, depth=depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        return [_unwrap_stringified_nested(item, depth=depth + 1) for item in value]
    if isinstance(value, str):
        stripped = value.strip()
        if (stripped.startswith("{") and stripped.endswith("}")) or (
            stripped.startswith("[") and stripped.endswith("]")
        ):
            try:
                parsed = json.loads(_TRAILING_COMMA_RE.sub(r"\1", stripped))
                if isinstance(parsed, (dict, list)):
                    return _unwrap_stringified_nested(parsed, depth=depth + 1)
            except json.JSONDecodeError:
                return value
    return value


def _make_tool_call_id(index: int = 0) -> str:
    return f"call_{uuid.uuid4().hex[:12]}_{index}"


def normalize_tool_call(tc: dict[str, Any], *, index: int = 0) -> dict[str, Any]:
    """Normalize a single OpenAI tool_call object (ensure id, type, clean JSON arguments)."""
    call_id = tc.get("id")
    if not isinstance(call_id, str) or not call_id.strip():
        call_id = _make_tool_call_id(index)

    fn = tc.get("function")
    if not isinstance(fn, dict):
        # Support flat {"name": ..., "arguments": ...} shape.
        name = str(tc.get("name", "")).strip()
        raw_args = tc.get("arguments", tc.get("args", tc.get("parameters", {})))
    else:
        name = str(fn.get("name", "")).strip()
        raw_args = fn.get("arguments", fn.get("args", fn.get("parameters", {})))

    if isinstance(raw_args, str):
        try:
            parsed_args = repair_json_string(raw_args)
        except ValueError:
            parsed_args = {}
    elif isinstance(raw_args, dict):
        parsed_args = raw_args
    elif raw_args is None:
        parsed_args = {}
    else:
        parsed_args = raw_args

    if isinstance(parsed_args, dict):
        parsed_args = _unwrap_stringified_nested(parsed_args)

    args_str = json.dumps(parsed_args, ensure_ascii=False)
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": args_str,
        },
    }


def _coerce_tool_call_dict(obj: Any, index: int) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None
    if isinstance(obj.get("function"), dict) and obj["function"].get("name"):
        return normalize_tool_call(obj, index=index)
    if isinstance(obj.get("name"), str) and obj["name"].strip():
        if any(k in obj for k in ("arguments", "args", "parameters")):
            return normalize_tool_call(obj, index=index)
    return None


def extract_text_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Extract <tool_call>...</tool_call> or fenced tool-call JSON emitted inline by small models."""
    if not text:
        return text, []

    found: list[dict[str, Any]] = []
    remaining = text

    def _replace_tag(match: re.Match[str]) -> str:
        payload = match.group(1).strip()
        try:
            obj = repair_json_string(payload)
        except ValueError:
            return match.group(0)
        if isinstance(obj, list):
            for item in obj:
                coerced = _coerce_tool_call_dict(item, len(found))
                if coerced:
                    found.append(coerced)
            return ""
        coerced = _coerce_tool_call_dict(obj, len(found))
        if coerced:
            found.append(coerced)
            return ""
        return match.group(0)

    remaining = _TOOL_CALL_TAG_RE.sub(_replace_tag, remaining)

    # Only scan fenced JSON blocks if no XML <tool_call> blocks matched.
    if not found and "```" in remaining:
        def _replace_fence(match: re.Match[str]) -> str:
            payload = match.group(1).strip()
            try:
                obj = repair_json_string(payload)
            except ValueError:
                return match.group(0)
            coerced = _coerce_tool_call_dict(obj, len(found))
            if coerced:
                found.append(coerced)
                return ""
            return match.group(0)

        remaining = _FENCED_JSON_RE.sub(_replace_fence, remaining)

    return remaining.strip(), found


def normalize_chat_completion(
    payload: dict[str, Any],
    *,
    strip_think: bool = True,
    extract_inline_tool_calls: bool = True,
) -> dict[str, Any]:
    """Normalize an OpenAI /v1/chat/completions response payload cleanly."""
    if not isinstance(payload, dict):
        return payload

    out = copy.deepcopy(payload)
    choices = out.get("choices")
    if not isinstance(choices, list):
        return out

    for choice in choices:
        if not isinstance(choice, dict):
            continue
        msg = choice.get("message")
        if not isinstance(msg, dict):
            continue

        msg.setdefault("role", "assistant")
        content = msg.get("content")
        tool_calls = msg.get("tool_calls")

        if isinstance(content, str) and strip_think:
            content = strip_thinking(content)

        normalized_calls: list[dict[str, Any]] = []
        if isinstance(tool_calls, list):
            for idx, tc in enumerate(tool_calls):
                if isinstance(tc, dict):
                    normalized_calls.append(normalize_tool_call(tc, index=idx))

        # Recover inline tool calls emitted in text when structured tool_calls are empty.
        if not normalized_calls and extract_inline_tool_calls and isinstance(content, str):
            cleaned_text, extracted = extract_text_tool_calls(content)
            if extracted:
                content = cleaned_text if cleaned_text else None
                normalized_calls = extracted

        msg["content"] = content
        if normalized_calls:
            msg["tool_calls"] = normalized_calls
            if choice.get("finish_reason") in (None, "", "stop"):
                choice["finish_reason"] = "tool_calls"
        elif "tool_calls" in msg and not msg["tool_calls"]:
            del msg["tool_calls"]

    return out
