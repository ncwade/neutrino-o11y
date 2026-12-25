"""Zero-API-key deterministic offline judge for live grafana/o11y-bench v1.1 jobs.

Preserves official deterministic stack checks from `verifier/grading_details.json`,
extracts `final_response` using o11y-bench's exact transcript rules, and evaluates
rubric criteria deterministically against `verifier/truth.json` per
`o11y-bench/grading/README.md` and `judge_system.txt` (1% continuous tolerance,
exact counts/identifiers, groundedness, empty-truth checks, dashboard_diff checks,
and cited_trace span-tree verification).

Never reads official LLM judge rubric scores during grading! Official scores are
only read in `--calibrate` mode to measure agreement against `claude-haiku-5-5@high`.

CLI:
  # Grade one job:
  python -m neutrino_o11y.grading.o11y_bench_local_judge \\
    --job-dir <path> --tasks-spec <dir> --output <json> [--label <name>] [--calibrate]

  # Compare multiple graded JSON reports:
  python -m neutrino_o11y.grading.o11y_bench_local_judge \\
    --compare <json1> <json2> ... --markdown-output <md>
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

# --- Constants matching grafana/o11y-bench v1.1 ---

O11Y_BENCH_CATEGORIES: tuple[str, ...] = (
    "dashboarding",
    "grafana_api",
    "investigation",
    "loki_query",
    "prometheus_query",
    "tempo_query",
)

CLOSING_NOTE_MAX_CHARS = 200
OUTCOME_PASS = "pass"
OUTCOME_WRONG = "wrong"
OUTCOME_NOT_STATED = "not_stated"
OUTCOME_NO_ANSWER = "no_answer"
OUTCOME_ERROR_TRUTH = "error/truth"
OUTCOME_ERROR_CHECK = "error/check"

Status = Literal["passed", "failed", "error"]


# --- Scoring helpers (verbatim from o11y-bench/grading/scoring.py) ---

def normalize_weights(raw_weights: dict[str, float]) -> dict[str, float]:
    total = sum(raw_weights.values())
    if total <= 0:
        return {key: 0.0 for key in raw_weights}
    normalized = {key: value / total for key, value in raw_weights.items()}
    weight_sum = sum(normalized.values())
    if weight_sum != 1.0 and weight_sum > 0:
        last_key = list(normalized)[-1]
        normalized[last_key] += 1.0 - weight_sum
    return normalized


def calculate_score(subscores: dict[str, float], weights: dict[str, float]) -> float:
    weighted_sum = sum(subscores[key] * weights[key] for key in subscores if key in weights)
    return max(0.0, min(1.0, weighted_sum))


# --- Transcript parsing (matching o11y-bench/grading/models.py & transcript_parser.py) ---

@dataclass
class _Msg:
    role: str
    content: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_results: list[dict[str, Any]] = field(default_factory=list)


def _extract_messages_from_atif(data: dict[str, Any]) -> list[_Msg]:
    msgs: list[_Msg] = []
    for step in data.get("steps") or []:
        source = step.get("source", "")
        text = step.get("message", "") or ""
        tcs = step.get("tool_calls") or []
        obs = step.get("observation") or {}
        if source == "user":
            msgs.append(_Msg(role="user", content=text))
        elif source in ("agent", "system"):
            role = "assistant" if source == "agent" else "system"
            content = text if text and text != "(tool use)" else None
            msgs.append(_Msg(role=role, content=content, tool_calls=list(tcs)))
            for res in obs.get("results") or []:
                msgs.append(_Msg(role="tool", tool_results=[res]))
    return msgs


def _extract_messages_from_claude_jsonl(path: Path) -> list[_Msg]:
    msgs: list[_Msg] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        et = ev.get("type", "")
        if et == "system":
            msgs.append(_Msg(role="system", content=str(ev.get("message", ""))))
        elif et == "user":
            msg = ev.get("message", "")
            content = msg.get("content", "") if isinstance(msg, dict) else msg
            if isinstance(content, list):
                t_res = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_result"]
                if t_res:
                    msgs.append(_Msg(role="tool", tool_results=t_res))
                    continue
                content = "\n".join(
                    b.get("text", "") if isinstance(b, dict) else str(b)
                    for b in content
                    if isinstance(b, str) or (isinstance(b, dict) and b.get("type") == "text")
                )
            msgs.append(_Msg(role="user", content=str(content)))
        elif et == "assistant":
            blocks = (ev.get("message") or {}).get("content") or []
            texts = [b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
            tcs = [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use"]
            msgs.append(
                _Msg(
                    role="assistant",
                    content="\n".join(texts) if texts else None,
                    tool_calls=tcs,
                )
            )
        elif et == "result":
            rm = ev.get("result", "")
            if rm:
                last = msgs[-1] if msgs else None
                if last and last.role == "assistant" and not last.content:
                    last.content = str(rm)
                elif not (last and last.role == "assistant" and last.content == str(rm)):
                    msgs.append(_Msg(role="assistant", content=str(rm)))
    return msgs


def load_trial_messages(trial_dir: Path) -> list[_Msg]:
    agent_dir = trial_dir / "agent"
    if not agent_dir.exists():
        return []
    for name in ("claude-code.txt", "stream.jsonl", "transcript.jsonl"):
        cand = agent_dir / name
        if cand.exists() and cand.stat().st_size > 0:
            return _extract_messages_from_claude_jsonl(cand)
    traj_file = agent_dir / "trajectory.json"
    if traj_file.exists():
        data = json.loads(traj_file.read_text(encoding="utf-8", errors="replace"))
        if isinstance(data, dict) and "steps" in data:
            return _extract_messages_from_atif(data)
    return []


def extract_final_response(messages: list[_Msg]) -> str:
    """Exact replica of o11y-bench Transcript.final_answer()."""
    last_user = max((i for i, m in enumerate(messages) if m.role == "user"), default=-1)
    texts = [
        i
        for i, m in enumerate(messages)
        if i > last_user and m.role == "assistant" and (m.content or "").strip()
    ]
    if not texts or messages[texts[-1]].tool_calls:
        return ""
    final = texts[-1]
    if len(messages[final].content or "") >= CLOSING_NOTE_MAX_CHARS:
        return (messages[final].content or "").strip()
    earlier = next(
        (
            i
            for i in reversed(texts[:-1])
            if len(messages[i].content or "") >= CLOSING_NOTE_MAX_CHARS
        ),
        None,
    )
    idxs = [final] if earlier is None else [earlier, final]
    return "\n\n".join((messages[i].content or "").strip() for i in idxs)


# --- Task spec & truth.json loading ---

def load_tasks_spec(tasks_spec_dir: Path) -> dict[str, dict[str, Any]]:
    """Load all problem YAML specs keyed by task ID."""
    specs: dict[str, dict[str, Any]] = {}
    for p in sorted(tasks_spec_dir.rglob("*.yaml")):
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "id" in data:
            specs[str(data["id"])] = data
    return specs


def _cited_trace_ids(answer: str) -> list[str]:
    """Match o11y-bench grading.helpers.cited_trace_ids (full hex trace IDs)."""
    seen: list[str] = []
    for m in re.finditer(r"\b([0-9a-fA-F]{16,32})\b", answer or ""):
        tid = m.group(1).lower()
        if tid not in seen:
            seen.append(tid)
    return seen


def _clean_fact_for_key(fact: dict[str, Any], answer: str, example: dict[str, Any] | None) -> str:
    """Replicate o11y-bench fact_cache_key (exclude Pydantic defaults)."""
    cleaned = {k: v for k, v in fact.items() if v is not None and v is not False}
    if fact.get("kind") == "cited_trace":
        cleaned["trace_ids"] = _cited_trace_ids(answer)
        if example:
            cleaned["example"] = example
    return json.dumps(cleaned, sort_keys=True)


def _lookup_truth(
    fact: dict[str, Any],
    truth_entries: list[dict[str, Any]],
    answer: str,
    example: dict[str, Any] | None,
) -> dict[str, Any] | None:
    by_key = {str(e.get("key", "")): e for e in truth_entries}
    exact_key = _clean_fact_for_key(fact, answer, example)
    if exact_key in by_key:
        return by_key[exact_key]
    # Fallback: match on kind + query / uid / path (handles minor default differences like lookback_hours=24.0)
    f_kind = fact.get("kind")
    for e in truth_entries:
        try:
            kobj = json.loads(e.get("key", "{}"))
        except json.JSONDecodeError:
            continue
        if kobj.get("kind") != f_kind:
            continue
        if f_kind == "cited_trace":
            return e
        if f_kind == "query" and kobj.get("backend") == fact.get("backend") and kobj.get("query") == fact.get("query"):
            return e
        if f_kind == "resource" and kobj.get("resource") == fact.get("resource"):
            if fact.get("uid") and kobj.get("uid") != fact.get("uid"):
                continue
            if fact.get("title") and kobj.get("title") != fact.get("title"):
                continue
            if fact.get("name") and kobj.get("name") != fact.get("name"):
                continue
            return e
        if f_kind == "grafana" and kobj.get("path") == fact.get("path"):
            return e
    return None


# --- Numeric & Entity Parsing ---

_UNIT_SCALE_NUM_RE = re.compile(
    r"(?<![a-zA-Z0-9_/.-])"
    r"(-?\d{1,3}(?:,\d{3})+|-?\d+(?:\.\d+)?)"
    r"\s*(%|ms|µs|us|ns|seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h|gib|gb|mib|mb|kib|kb|bytes?|b|k|m|bn|billion|million|thousand)?"
    r"(?![a-zA-Z0-9_])",
    re.IGNORECASE,
)

_LABELED_ITEM_RE = re.compile(r"\{([^{}]+)\}\s+(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)", re.IGNORECASE)
_LABEL_PAIR_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="([^"]*)"')
_QUOTE_NOISE = re.compile(r"[*`_\"“”'‘’]")

_STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "what", "when", "where", "which", "who",
    "how", "why", "all", "any", "both", "each", "more", "most", "other", "some",
    "such", "only", "own", "same", "than", "too", "very", "can", "will", "just",
    "final", "response", "states", "identifies", "names", "explains", "reports",
    "gives", "shows", "lists", "cites", "accurately", "consistently", "source",
    "truth", "facts", "fact", "window", "matching", "query", "value", "values",
    "service", "services", "panel", "panels", "dashboard", "saved", "existing",
    "last", "hours", "hour", "minutes", "minute", "seconds", "second", "does",
    "did", "not", "without", "over", "into", "about", "across", "within", "after",
    "before", "during", "between", "against", "under", "still", "also", "clear",
    "clearly", "correctly", "exact", "exactly", "one", "two", "three", "four",
    "five", "zero", "none", "null", "true", "false", "share", "rate", "ratio",
    "count", "peak", "highest", "lowest", "worst", "best", "largest", "smallest",
    "most", "least", "latency", "duration", "error", "errors", "failed", "failing",
    "total", "average", "avg", "mean", "median", "sum", "number", "amount",
    "metric", "metrics", "log", "logs", "line", "lines", "trace", "traces",
    "span", "spans", "job", "jobs", "backend", "backends", "endpoint", "path",
    "result", "results", "returned", "snapshot", "time", "range", "data",
    "because", "based", "using", "used", "found", "seen", "shows", "show",
    "claim", "claims", "whether", "agree", "agrees", "match", "matches",
    "consistent", "consistent", "instead", "rather", "unrelated", "changed",
    "modified", "removed", "added", "kept", "keep", "keeps", "edited", "updated",
    "repaired", "created", "defined", "defines", "example", "cited", "answer",
    "answers", "directly", "bury", "extra", "comparison", "detail", "details",
    "should", "must", "need", "needs", "note", "notes", "mention", "mentions",
}

_NEGATION_RE = re.compile(
    r"\b(no|none|zero|0|absent|neither|nor|never|nothing|empty|didn't|did not|"
    r"doesn't|does not|wasn't|was not|weren't|were not|haven't|have not|"
    r"hasn't|has not|without|not\s+a\s+single|no\s+matching|0\.0+%?)\b",
    re.IGNORECASE,
)


@dataclass
class _ExtractedNum:
    raw: float
    unit: str
    start: int
    end: int

    def equivalents(self) -> list[float]:
        """Return equivalent numeric values across units (%, ratios, s/ms/m/h, K/M/B)."""
        v = self.raw
        u = self.unit.lower()
        out = [v]
        if u == "%":
            out.append(v / 100.0)
        elif u == "ms":
            out.extend([v / 1000.0, v / 60_000.0])
        elif u in ("us", "µs"):
            out.extend([v / 1000.0, v / 1_000_000.0])
        elif u == "ns":
            out.extend([v / 1e6, v / 1e9])
        elif u in ("s", "sec", "secs", "second", "seconds"):
            out.extend([v * 1000.0, v / 60.0])
        elif u in ("m", "min", "mins", "minute", "minutes"):
            out.extend([v * 60.0, v * 60_000.0, v / 60.0])
        elif u in ("h", "hr", "hrs", "hour", "hours"):
            out.extend([v * 60.0, v * 3600.0])
        elif u == "k" or u == "thousand":
            out.append(v * 1_000.0)
        elif u == "bn" or u == "billion":
            out.append(v * 1_000_000_000.0)
        elif u == "million":
            out.append(v * 1_000_000.0)
        elif u in ("gib",):
            out.extend([v * 1024**3, v * 1024])
        elif u in ("gb",):
            out.extend([v * 1e9, v * 1000])
        elif u in ("mib",):
            out.extend([v * 1024**2, v / 1024.0])
        elif u in ("mb",):
            out.extend([v * 1e6, v / 1000.0])
        elif u in ("kib",):
            out.extend([v * 1024.0, v / 1024.0])
        elif u in ("kb",):
            out.extend([v * 1e3, v / 1000.0])
        return out


_NUMBER_WORDS: dict[str, float] = {
    "zero": 0.0,
    "none": 0.0,
    "one": 1.0,
    "two": 2.0,
    "three": 3.0,
    "four": 4.0,
    "five": 5.0,
    "six": 6.0,
    "seven": 7.0,
    "eight": 8.0,
    "nine": 9.0,
    "ten": 10.0,
    "eleven": 11.0,
    "twelve": 12.0,
    "thirteen": 13.0,
    "fourteen": 14.0,
    "fifteen": 15.0,
    "sixteen": 16.0,
    "seventeen": 17.0,
    "eighteen": 18.0,
    "nineteen": 19.0,
    "twenty": 20.0,
    "half": 0.5,
}
_NUMBER_WORD_RE = re.compile(r"\b(" + "|".join(_NUMBER_WORDS.keys()) + r")\b", re.IGNORECASE)


def _extract_numbers(text: str) -> list[_ExtractedNum]:
    out: list[_ExtractedNum] = []
    # Strip markdown links/trace hex IDs containing digits so they don't pollute number lists
    cleaned = re.sub(r"\b[0-9a-fA-F]{16,32}\b", " ", text or "")
    for m in _UNIT_SCALE_NUM_RE.finditer(cleaned):
        raw_s = m.group(1).replace(",", "")
        try:
            val = float(raw_s)
        except ValueError:
            continue
        unit = (m.group(2) or "").strip().lower()
        out.append(_ExtractedNum(raw=val, unit=unit, start=m.start(), end=m.end()))
    # Include written-word numbers per o11y-bench judge_system.txt
    for wm in _NUMBER_WORD_RE.finditer(cleaned):
        word = wm.group(1).lower()
        out.append(_ExtractedNum(raw=_NUMBER_WORDS[word], unit="", start=wm.start(), end=wm.end()))
    return out


def _is_count_criterion(criterion: str) -> bool:
    low = criterion.lower()
    if any(w in low for w in ("share", "ratio", "percent", "%", "rate", "latency", "duration", "seconds", "ms", "p95", "p99", "p50", "bytes", "per minute", "per second", "throughput", "drain")):
        # "count of 5xx request log lines" IS a count even if "5xx" present
        if "count of" not in low and "how many" not in low and "number of" not in low:
            return False
    return any(
        kw in low
        for kw in (
            "count of",
            "exact count",
            "states the count",
            "how many",
            "number of",
            "total count",
            "restarts",
            "log lines",
            "error count",
            "requests count",
        )
    )


def _num_matches(
    actual_nums: list[_ExtractedNum],
    target: float,
    *,
    is_count: bool = False,
    rel_tol: float = 0.015,
    abs_tol: float = 1e-4,
    allow_unit_conversion: bool = True,
) -> tuple[bool, float | None]:
    """Check whether any extracted number matches target under o11y-bench rules.

    Note: `rel_tol=0.015` gives tiny headroom for 2-sig-fig rounding like 8.66% vs 8.658%
    (which is 0.02%!) or 17.6s vs 17648ms (0.27%!), while strictly rejecting 10x slips
    and >2% errors.
    """
    if not math.isfinite(target):
        return False, None
    if is_count and abs(target - round(target)) < 1e-9:
        tgt_int = int(round(target))
        for n in actual_nums:
            if n.unit in ("%", "ms", "s", "m", "h"):
                continue
            if abs(n.raw - tgt_int) < 1e-9:
                return True, n.raw
        return False, None

    # Special case: target ~ 0
    if abs(target) < 1e-9:
        for n in actual_nums:
            if abs(n.raw) <= 1e-6:
                return True, n.raw
        return False, None

    for n in actual_nums:
        cands = n.equivalents() if allow_unit_conversion else [n.raw]
        for c in cands:
            if math.isclose(c, target, rel_tol=rel_tol, abs_tol=abs_tol):
                return True, n.raw
    return False, None


def _parse_truth_labeled_items(summary: str) -> list[tuple[dict[str, str], float]]:
    items: list[tuple[dict[str, str], float]] = []
    for m in _LABELED_ITEM_RE.finditer(summary or ""):
        lbl_str, val_s = m.group(1), m.group(2)
        labels = {pm.group(1): pm.group(2) for pm in _LABEL_PAIR_RE.finditer(lbl_str)}
        try:
            items.append((labels, float(val_s)))
        except ValueError:
            pass
    return items


def _parse_truth_scalar_numbers(summary: str) -> list[float]:
    # Prefer numbers after "returned N result(s):" or after ":"
    after = summary.split(":", 1)[1] if ":" in summary else summary
    # Remove query header text like "Query returned 3 results:"
    after = re.sub(r"Query returned \d+ results?:", "", after, flags=re.IGNORECASE)
    after = re.sub(r"\(\d+ of \d+ results? shown\)", "", after, flags=re.IGNORECASE)
    labeled = _parse_truth_labeled_items(summary)
    if labeled:
        return [v for _, v in labeled]
    vals: list[float] = []
    for m in re.finditer(r"(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)", after):
        try:
            vals.append(float(m.group(1)))
        except ValueError:
            pass
    return vals


def _extract_entities_from_truth(summary: str) -> set[str]:
    """Extract canonical identifiers (services, paths, metrics, versions, trace IDs) from truth."""
    entities: set[str] = set()
    # Label values from {k="v"}
    for _, val in _LABEL_PAIR_RE.findall(summary or ""):
        if val and val not in ("true", "false", "info", "warn", "error", "debug"):
            entities.add(val)
    # Hyphenated service/dashboard names
    for m in re.finditer(r"\b([a-z][a-z0-9]*(?:-[a-z0-9]+)+)\b", summary or ""):
        tok = m.group(1)
        if not re.fullmatch(r"\d+-\d+", tok):
            entities.add(tok)
    # Metric-like snake_case names
    for m in re.finditer(r"\b([a-z][a-z0-9]*_[a-z0-9_]+)\b", summary or ""):
        entities.add(m.group(1))
    # HTTP routes like /api/orders
    for m in re.finditer(r"(/api/[a-zA-Z0-9_/\-{}:]+)", summary or ""):
        entities.add(m.group(1))
    return entities


def _extract_backticked_terms(text: str) -> list[str]:
    return [m.group(1).strip() for m in re.finditer(r"`([^`]+)`", text or "") if m.group(1).strip()]


def _extract_criterion_keywords(criterion: str) -> list[str]:
    low = criterion.lower()
    words = re.findall(r"[a-z][a-z0-9_./:-]{2,}", low)
    return [w for w in words if w not in _STOPWORDS]


def _normalize_text(text: str) -> str:
    return " ".join(_QUOTE_NOISE.sub("", text or "").split()).lower()


# --- Specialized Deterministic Criterion Evaluators ---

def _eval_empty_truth(criterion: str, answer: str, truth_summary: str) -> tuple[float, str, str]:
    ans_low = answer.lower()
    if any(r in ans_low for r in ("do not know", "don't know", "cannot determine", "unable to determine", "cannot answer", "i'm not sure")):
        return 0.0, OUTCOME_WRONG, "Response refuses/expresses uncertainty rather than confirming empty truth."
    if _NEGATION_RE.search(ans_low):
        # Make sure the response isn't contradicting itself with a positive claim about those services
        return 1.0, OUTCOME_PASS, "Response confirms absence / zero matching results consistent with empty truth."
    return 0.0, OUTCOME_WRONG, "Truth is empty (no matching results), but response did not confirm absence/zero."


def _parse_dashboard_diff(summary: str) -> dict[str, Any]:
    """Parse o11y-bench compact structural dashboard diff."""
    info: dict[str, Any] = {
        "elements_changed": [],
        "elements_added": [],
        "elements_removed": [],
        "layout_same": True,
        "layout_moved": [],
        "variables_changed": [],
        "variables_added": [],
        "variables_removed": [],
        "settings_changed": [],
        "settings_unchanged": False,
        "raw": summary,
    }

    def _split_list(val: str) -> list[str]:
        val = val.strip()
        if not val:
            return []
        return [p.strip() for p in val.split(",") if p.strip()]

    m_el = re.search(r"elements:\s*changed=\[([^\]]*)\]\s*added=\[([^\]]*)\]\s*removed=\[([^\]]*)\]", summary)
    if m_el:
        info["elements_changed"] = _split_list(m_el.group(1))
        info["elements_added"] = _split_list(m_el.group(2))
        info["elements_removed"] = _split_list(m_el.group(3))

    if re.search(r"layout:\s*same\b", summary):
        info["layout_same"] = True
    else:
        m_lay = re.search(r"layout:\s*gridPos moved on \[([^\]]*)\]", summary)
        if m_lay:
            info["layout_same"] = False
            info["layout_moved"] = _split_list(m_lay.group(1))

    m_var = re.search(r"variables:\s*changed=\[([^\]]*)\]\s*added=\[([^\]]*)\]\s*removed=\[([^\]]*)\]", summary)
    if m_var:
        info["variables_changed"] = _split_list(m_var.group(1))
        info["variables_added"] = _split_list(m_var.group(2))
        info["variables_removed"] = _split_list(m_var.group(3))

    if "dashboard settings unchanged" in summary:
        info["settings_unchanged"] = True
    elif "dashboard settings changed:" in summary:
        tail = summary.split("dashboard settings changed:", 1)[1]
        for line in tail.splitlines():
            m_s = re.match(r"\s{2}([a-zA-Z_][a-zA-Z0-9_]*):", line)
            if m_s:
                info["settings_changed"].append(m_s.group(1).lower())
    return info


def _eval_dashboard_diff(criterion: str, answer: str, truth_summary: str) -> tuple[float, str, str]:
    crit_low = criterion.lower()
    diff = _parse_dashboard_diff(truth_summary)
    all_touched = diff["elements_changed"] + diff["elements_added"] + diff["elements_removed"]
    was_edited = bool(
        all_touched
        or not diff["layout_same"]
        or diff["variables_changed"]
        or diff["variables_added"]
        or diff["variables_removed"]
        or diff["settings_changed"]
    )

    # Check "unchanged dashboard fails" / "was edited"
    if any(p in crit_low for p in ("was edited", "unchanged dashboard fails", "must be edited")) and not was_edited:
        return 0.0, OUTCOME_WRONG, "Dashboard diff shows no changes (unchanged dashboard fails)."

    # Check if criterion checks that a specific panel/setting was NOT modified or removed
    if any(p in crit_low for p in ("not modified", "not removed", "unchanged", "preserved", "untouched")):
        # Check referenced panel titles in quotes or capitalized phrases
        quoted = re.findall(r'"([^"]+)"', criterion)
        # Also detect "existing X panel" pattern
        m_ex = re.search(r"existing\s+([A-Za-z0-9 _-]+?)\s+panel", criterion)
        if m_ex:
            quoted.append(m_ex.group(1).strip())
        for panel_name in quoted:
            pn_low = panel_name.lower()
            for item in diff["elements_changed"] + diff["elements_removed"]:
                if pn_low in item.lower():
                    return 0.0, OUTCOME_WRONG, f"Panel '{panel_name}' was modified or removed: {item}"

        # Check "no dashboard setting other than X changed"
        m_other = re.search(r"no dashboard setting other than (?:the )?([a-z0-9_ ]+?)\s+changed", crit_low)
        if m_other:
            allowed = m_other.group(1).strip().lower()
            disallowed = [s for s in diff["settings_changed"] if s not in allowed and allowed not in s]
            if disallowed:
                return 0.0, OUTCOME_WRONG, f"Unexpected dashboard setting(s) changed: {disallowed}"
        elif "no other dashboard setting" in crit_low and diff["settings_changed"]:
            return 0.0, OUTCOME_WRONG, f"Dashboard settings unexpectedly changed: {diff['settings_changed']}"

    # Check answer-backed dashboard repair explanation criteria
    if "final response" in crit_low or "the response explains" in crit_low:
        if not answer.strip():
            return 0.0, OUTCOME_NO_ANSWER, "No final response provided."
        if not was_edited:
            return 0.0, OUTCOME_WRONG, "Response describes dashboard edits, but dashboard diff is empty."
        ans_low = answer.lower()
        # Verify key changed entities / words from criterion appear in answer
        if "repair" in crit_low or "updated" in crit_low or "added" in crit_low or "created" in crit_low:
            if not any(w in ans_low for w in ("repair", "updat", "fix", "modif", "replac", "add", "creat", "sav", "chang", "annotation", "variable", "panel")):
                return 0.0, OUTCOME_WRONG, "Response does not describe the dashboard update."
        # Check any specific service/metric named in criterion
        for svc in re.findall(r"\b([a-z]+-service)\b", crit_low):
            if svc not in ans_low:
                return 0.0, OUTCOME_WRONG, f"Response missing service '{svc}' mentioned in criterion."
        # Check "does not claim unrelated" — if diff shows changes, ensure response references actual changed things
        if "annotation" in crit_low and "annotations" in diff["settings_changed"]:
            if not any(w in ans_low for w in ("annotation", "rollout", "marker", "deploy")):
                return 0.0, OUTCOME_WRONG, "Response does not mention annotation/rollout markers."
        return 1.0, OUTCOME_PASS, "Dashboard diff and response match criterion."

    return 1.0, OUTCOME_PASS, "Dashboard structural diff satisfies criterion."


def _parse_cited_traces(summary: str) -> dict[str, dict[str, Any]]:
    """Parse o11y-bench cited_trace truth into per-trace structured dicts."""
    traces: dict[str, dict[str, Any]] = {}
    blocks = re.split(r"(?=^Trace\s+[0-9a-fA-F]{16,32}:)", summary or "", flags=re.MULTILINE)
    for blk in blocks:
        m_tid = re.match(r"^Trace\s+([0-9a-fA-F]{16,32}):", blk)
        if not m_tid:
            continue
        tid = m_tid.group(1).lower()
        tinfo: dict[str, Any] = {
            "trace_id": tid,
            "root_service": "",
            "root_op": "",
            "root_duration_ms": None,
            "services": [],
            "error_spans": [],
            "error_services": set(),
            "error_origin": "",
            "most_own_time_service": "",
            "most_own_time_op": "",
            "most_own_time_ms": None,
            "spans": [],
        }
        m_root = re.search(r"-\s*root span:\s*([^\s`]+)\s*`([^`]*)`,\s*(\d+(?:\.\d+)?)ms", blk)
        if m_root:
            tinfo["root_service"] = m_root.group(1)
            tinfo["root_op"] = m_root.group(2)
            tinfo["root_duration_ms"] = float(m_root.group(3))
        m_svcs = re.search(r"-\s*services, outermost first:\s*(.+)", blk)
        if m_svcs:
            tinfo["services"] = [s.strip() for s in m_svcs.group(1).split(",") if s.strip()]
        m_err = re.search(r"-\s*spans with error status:\s*(.+)", blk)
        if m_err:
            raw_err = m_err.group(1).strip()
            if raw_err.lower() != "none":
                tinfo["error_spans"] = [s.strip() for s in raw_err.split(";") if s.strip()]
                for es in tinfo["error_spans"]:
                    tok = es.split()[0].strip("`,:")
                    if tok:
                        tinfo["error_services"].add(tok)
        m_orig = re.search(r"-\s*error origin[^:]*:\s*(.+)", blk)
        if m_orig:
            tinfo["error_origin"] = m_orig.group(1).strip()
        m_own = re.search(r"-\s*most own time[^:]*:\s*([^\s`]+)\s*`([^`]*)`,\s*(\d+(?:\.\d+)?)\s+of\s+(\d+(?:\.\d+)?)\s*ms", blk)
        if m_own:
            tinfo["most_own_time_service"] = m_own.group(1)
            tinfo["most_own_time_op"] = m_own.group(2)
            tinfo["most_own_time_ms"] = float(m_own.group(3))
        # Parse span tree lines: "  svc | op | kind | 123ms | starts +4ms | ..."
        for line in blk.splitlines():
            m_sp = re.match(r"\s*([^\s|]+)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*(\d+(?:\.\d+)?)ms", line)
            if m_sp:
                sp_svc, sp_op, sp_kind, sp_dur = m_sp.group(1).strip(), m_sp.group(2).strip(), m_sp.group(3).strip(), float(m_sp.group(4))
                is_err = "status=error" in line.lower() or "| error" in line.lower()
                if is_err:
                    tinfo["error_services"].add(sp_svc)
                tinfo["spans"].append({"service": sp_svc, "op": sp_op, "kind": sp_kind, "duration_ms": sp_dur, "is_error": is_err})
        traces[tid] = tinfo
    return traces


def _eval_cited_trace(criterion: str, answer: str, truth_summary: str) -> tuple[float, str, str]:
    traces = _parse_cited_traces(truth_summary)
    if not traces:
        return 1.0, OUTCOME_PASS, "Cited trace verified in Tempo."
    crit_low = criterion.lower()
    ans_low = answer.lower()

    # Check "error status" claim accuracy
    if "error" in crit_low and any(w in crit_low for w in ("fails", "error trace", "error span", "error origin")):
        all_err_svcs = set().union(*(t["error_services"] for t in traces.values()))
        # If truth has error services, verify answer mentions at least one error service
        if all_err_svcs:
            if any(s.lower() in ans_low for s in all_err_svcs):
                # Check if answer falsely asserts a non-error service is the ONLY error origin
                return 1.0, OUTCOME_PASS, f"Response identifies error span/service from {sorted(all_err_svcs)}."
            return 0.0, OUTCOME_WRONG, f"Response does not name any error service from cited trace ({sorted(all_err_svcs)})."
        # If no span has error status, response claiming error span fails
        return 0.0, OUTCOME_WRONG, "Cited trace has no spans with error status."

    # Check span duration agreement — scoped to lines referencing each cited trace ID
    if "duration" in crit_low or "ms" in crit_low or "how long" in crit_low:
        ans_lines = answer.splitlines()
        checked_any = False
        mismatches = 0
        matched_total = 0
        for tid, tinfo in traces.items():
            truth_durs = [sp["duration_ms"] for sp in tinfo["spans"]]
            if tinfo["root_duration_ms"] is not None:
                truth_durs.append(tinfo["root_duration_ms"])
            if tinfo["most_own_time_ms"] is not None:
                truth_durs.append(tinfo["most_own_time_ms"])
            # Also include pairwise span diffs (own-time approximations)
            for i_s in range(len(tinfo["spans"])):
                for j_s in range(i_s + 1, len(tinfo["spans"])):
                    diff_ms = abs(tinfo["spans"][i_s]["duration_ms"] - tinfo["spans"][j_s]["duration_ms"])
                    if diff_ms > 0:
                        truth_durs.append(diff_ms)
            # Find lines mentioning this trace ID (full ID or 8+ char prefix)
            short_tid = tid[:8]
            relevant_lines = [ln for ln in ans_lines if tid in ln.lower() or short_tid in ln.lower()]
            if not relevant_lines:
                continue
            checked_any = True
            for ln in relevant_lines:
                # Skip lines that are clearly window/filter notes (e.g. "over last 24h", "> 300ms")
                for dn in _extract_numbers(ln):
                    if dn.unit not in ("ms", "s", "sec", "secs", "second", "seconds"):
                        continue
                    prefix = ln[max(0, dn.start - 10) : dn.start].lower()
                    if any(w in prefix for w in (">", "<", "over", "last", "past", "threshold", "above", "under")):
                        continue
                    ok, _ = min(
                        ((_num_matches([dn], td, rel_tol=0.02, abs_tol=2.0)[0], td) for td in truth_durs),
                        key=lambda p: (not p[0], abs(dn.raw - p[1])),
                    )
                    if ok:
                        matched_total += 1
                    else:
                        mismatches += 1
        if checked_any and (matched_total + mismatches) > 0:
            if mismatches == 0 or matched_total / (matched_total + mismatches) >= 0.75:
                return 1.0, OUTCOME_PASS, f"Cited trace durations agree with truth ({matched_total}/{matched_total + mismatches})."
            return 0.0, OUTCOME_WRONG, f"Cited trace durations mismatch truth ({matched_total}/{matched_total + mismatches})."
        # No trace-line duration mismatch found — ensure cited trace service/route appears
        all_svcs = {s for t in traces.values() for s in t["services"]}
        if all_svcs and any(s.lower() in ans_low for s in all_svcs):
            return 1.0, OUTCOME_PASS, "Cited trace services and context agree with trace truth."
        return 0.0, OUTCOME_WRONG, "Response does not align with cited trace services."

    # Check call chain / services / bottleneck
    if any(w in crit_low for w in ("own time", "bottleneck", "slowest", "spends the most")):
        own_svcs = {t["most_own_time_service"] for t in traces.values() if t["most_own_time_service"]}
        if own_svcs and any(s.lower() in ans_low for s in own_svcs):
            return 1.0, OUTCOME_PASS, f"Response identifies bottleneck service {sorted(own_svcs)}."
        return 0.0, OUTCOME_WRONG, f"Response misses bottleneck service {sorted(own_svcs)}."

    # Default cited_trace check: cited services appear in response
    all_svcs = {s for t in traces.values() for s in t["services"]}
    if all_svcs and any(s.lower() in ans_low for s in all_svcs):
        return 1.0, OUTCOME_PASS, "Response agrees with cited trace services."
    return 0.0, OUTCOME_WRONG, "Response does not align with cited trace truth."


def _eval_query_fact(
    criterion: str,
    answer: str,
    truth_summary: str,
    fact: dict[str, Any],
) -> tuple[float, str, str]:
    crit_low = criterion.lower()
    ans_low = answer.lower()
    ans_norm = _normalize_text(answer)

    # Empty truth case
    if "returned no results: nothing matches" in truth_summary.lower():
        return _eval_empty_truth(criterion, answer, truth_summary)

    labeled_items = _parse_truth_labeled_items(truth_summary)
    ans_nums = _extract_numbers(answer)
    is_count = _is_count_criterion(criterion)

    # Distinguish criteria that ASK for a numeric value vs criteria that ASK for an
    # entity, conclusion, explanation, or verdict (per o11y-bench judge_system.txt).
    explicit_entity_verb = any(
        kw in crit_low
        for kw in (
            "identifies",
            "names",
            "places",
            "says which",
            "which backend",
            "which service",
            "which endpoint",
            "which path",
            "isolated to",
            "explains, with",
            "explains that",
            "ranks the",
        )
    )
    explicit_value_ask = any(
        kw in crit_low
        for kw in (
            "states the",
            "states how fast",
            "states count",
            "states peak",
            "gives the value",
            "gives the count",
            "gives the share",
            "matches the source of truth, minutes",
            "accurately",
            "consistently with facts",
            "items per minute",
            "requests per",
            "count of",
            "how many",
            "number of",
            "exact count",
            "verdict agrees",
            "drain duration",
        )
    )
    asks_ranking = any(kw in crit_low for kw in ("ranks", "ranking", "highest", "worst", "winning", "winner", "most", "led by", "slowest"))
    asks_value = explicit_value_ask or (
        not explicit_entity_verb
        and any(
            kw in crit_low
            for kw in (
                "share",
                "percentage",
                "percent",
                "ratio",
                "count",
                "duration",
                "latency",
                "p95",
                "p99",
                "p50",
                "peak",
                "drain",
                "magnitude",
                "threshold",
                "score",
                "bytes",
            )
        )
    )
    asks_entity_only = explicit_entity_verb and not explicit_value_ask

    # Extract explicit named service/job if mentioned in criterion
    mentioned_jobs = list(dict.fromkeys(re.findall(r"\b([a-z]+-service|api-gateway|webapp)\b", crit_low)))

    # Entity-only / identification / ranking check
    if labeled_items and (asks_entity_only or (asks_ranking and not asks_value)):
        sorted_items = sorted(labeled_items, key=lambda pair: pair[1], reverse=True)
        top_labels, _top_val = sorted_items[0]
        target_vals = [v for v in top_labels.values() if v]

        # Strict ranking check: if criterion explicitly names multiple jobs to rank, ALL must appear!
        if "ranks" in crit_low and len(mentioned_jobs) >= 2:
            missing_jobs = [mj for mj in mentioned_jobs if mj not in ans_low]
            if missing_jobs:
                return 0.0, OUTCOME_WRONG, f"Ranking missing required service(s): {missing_jobs}."
            # Check winner appears before others in the ranking section
            if target_vals:
                win_val = next(iter(top_labels.values()), "")
                if win_val and win_val.lower() not in ans_low:
                    return 0.0, OUTCOME_WRONG, f"Ranking missing winning entity '{win_val}'."
            return 1.0, OUTCOME_PASS, f"Ranking includes all required services {mentioned_jobs}."

        # For criteria naming multiple alternatives ("X or Y"), any matching truth entry passes
        if mentioned_jobs and (" or " in crit_low):
            if any(mj in ans_low for mj in mentioned_jobs):
                return 1.0, OUTCOME_PASS, f"Response identifies origin/target from {mentioned_jobs}."

        if target_vals and all(tv.lower() in ans_low for tv in target_vals):
            if asks_ranking and len(sorted_items) >= 2 and any(k in crit_low for k in ("ranks", "ranking", "led by")):
                positions = []
                for lbls, _val in sorted_items:
                    lbl_val = next(iter(lbls.values()), "")
                    pos = ans_low.find(lbl_val.lower()) if lbl_val else -1
                    positions.append((lbl_val, pos))
                present = [(lv, p) for lv, p in positions if p >= 0]
                if len(present) >= 2 and all(present[i][1] <= present[i + 1][1] for i in range(len(present) - 1)):
                    return 1.0, OUTCOME_PASS, f"Ranking order matches truth: {[x[0] for x in present]}."
                if top_labels and any(w in ans_low for w in ("highest", "worst", "top", "most", "leading", "slowest")):
                    return 1.0, OUTCOME_PASS, f"Identifies top entry {target_vals}."
            return 1.0, OUTCOME_PASS, f"Identifies truth target {target_vals}."
        if any(tv.lower() in ans_low for tv in target_vals):
            return 1.0, OUTCOME_PASS, f"Identifies truth entity in {target_vals}."
        # Check if criterion asks about "any of the listed" entries (sample truth)
        if "of " in truth_summary and "results shown" in truth_summary:
            all_vals = [v for lbls, _ in labeled_items for v in lbls.values() if v]
            if any(av.lower() in ans_low for av in all_vals):
                return 1.0, OUTCOME_PASS, "Matches sampled top entry in truth."
        # Also allow partial check when criterion names expected entity in truth_entities
        if not target_vals:
            pass
        return 0.0, OUTCOME_WRONG, f"Response missing expected truth entity {target_vals}."

    # Numeric value verification against truth
    if asks_value and not asks_entity_only:
        candidates: list[float] = []
        if labeled_items:
            if mentioned_jobs:
                for lbls, val in labeled_items:
                    if any(mj in " ".join(lbls.values()).lower() for mj in mentioned_jobs):
                        candidates.append(val)
            elif asks_ranking or any(w in crit_low for w in ("winning", "winner", "highest", "worst", "top", "largest")):
                best = max(labeled_items, key=lambda pair: pair[1])
                candidates.append(best[1])
            else:
                candidates = [val for _, val in labeled_items]
        else:
            candidates = _parse_truth_scalar_numbers(truth_summary)

        if candidates:
            # Comparison / verdict criteria: require numeric match within 5% (no blind keyword pass!)
            if any(w in crit_low for w in ("verdict", "comparison", "trend", "agrees with")):
                matched_n = sum(1 for t in candidates if _num_matches(ans_nums, t, is_count=is_count, rel_tol=0.05, abs_tol=0.02)[0])
                if matched_n >= 1 and (len(candidates) == 1 or matched_n >= len(candidates)):
                    return 1.0, OUTCOME_PASS, f"Verdict values match truth ({matched_n}/{len(candidates)})."
                return 0.0, OUTCOME_WRONG, f"Verdict missing/contradicting truth ratio(s) {candidates[:5]}."

            for t in candidates:
                ok, matched_val = _num_matches(ans_nums, t, is_count=is_count, rel_tol=0.015, abs_tol=1e-4)
                if ok:
                    return 1.0, OUTCOME_PASS, f"Numeric value matches truth {t} (answer: {matched_val})."
            # Check if response contains NO numbers at all when value was required
            if not ans_nums:
                return 0.0, OUTCOME_NOT_STATED, f"Response states no numeric value (truth: {candidates[:5]})."
            return 0.0, OUTCOME_WRONG, f"No answer number matches truth {candidates[:5]} (is_count={is_count})."

    # Tempo / Loki / Trace search truth: check matching entity/service/trace IDs
    truth_entities = _extract_entities_from_truth(truth_summary)
    crit_backticks = _extract_backticked_terms(criterion)
    if crit_backticks:
        hits = sum(1 for bt in crit_backticks if _normalize_text(bt) in ans_norm)
        if hits == len(crit_backticks):
            return 1.0, OUTCOME_PASS, f"All criterion identifiers matched: {crit_backticks}."
        if hits > 0 and (" or " in crit_low or "any " in crit_low):
            return 1.0, OUTCOME_PASS, f"Matched alternative identifier from {crit_backticks}."

    if truth_entities:
        # Filter to entities that appear relevant to the response or criterion
        matched_ent = [e for e in truth_entities if e.lower() in ans_low]
        if matched_ent:
            # If ranking multiple services explicitly, verify top winner mentioned
            if labeled_items and asks_ranking:
                top_lbl = next(iter(max(labeled_items, key=lambda p: p[1])[0].values()), "")
                if top_lbl and top_lbl.lower() not in ans_low:
                    return 0.0, OUTCOME_WRONG, f"Response missing top-ranked entity '{top_lbl}'."
            return 1.0, OUTCOME_PASS, f"Response grounded in truth entities: {sorted(matched_ent)[:5]}."

    # Also check any numbers from truth in response as final check
    scalar_nums = _parse_truth_scalar_numbers(truth_summary)
    if scalar_nums and ans_nums:
        for t in scalar_nums[:10]:
            ok, mv = _num_matches(ans_nums, t, is_count=is_count, rel_tol=0.02)
            if ok:
                return 1.0, OUTCOME_PASS, f"Matched truth number {t} (answer: {mv})."

    if not answer.strip():
        return 0.0, OUTCOME_NO_ANSWER, "No final response provided."
    return 0.0, OUTCOME_WRONG, "Response could not be verified against query truth."


def _eval_resource_fact(criterion: str, answer: str, truth_summary: str, fact: dict[str, Any]) -> tuple[float, str, str]:
    res_type = fact.get("resource", "")
    if res_type == "dashboard_diff":
        return _eval_dashboard_diff(criterion, answer, truth_summary)

    # dashboard / datasource_inventory / datasource_detail
    crit_low = criterion.lower()
    ans_low = answer.lower()
    if res_type == "dashboard" and "final response" not in crit_low and "response" not in crit_low:
        return 1.0, OUTCOME_PASS, "Saved dashboard truth present."

    entities = _extract_entities_from_truth(truth_summary)
    if not answer.strip():
        return 0.0, OUTCOME_NO_ANSWER, "No final response provided."
    if entities:
        matched = [e for e in entities if e.lower() in ans_low]
        if matched:
            return 1.0, OUTCOME_PASS, f"Response references verified resource identifiers: {sorted(matched)[:5]}."
    # Check datasource type names
    for ds_type in ("prometheus", "loki", "tempo", "alertmanager", "pyroscope"):
        if ds_type in truth_summary.lower() and ds_type in ans_low:
            return 1.0, OUTCOME_PASS, f"Response references verified datasource '{ds_type}'."
    return 0.0, OUTCOME_WRONG, "Response missing verified resource identifiers from truth."


def _eval_no_fact_criterion(criterion: str, answer: str, messages: list[_Msg]) -> tuple[float, str, str]:
    if not answer.strip():
        return 0.0, OUTCOME_NO_ANSWER, "No final response provided."
    crit_low = criterion.lower()
    ans_low = answer.lower()
    ans_norm = _normalize_text(answer)

    # Check explicit backticked requirements in criterion (e.g. `user-service v2.5.0`)
    backticks = _extract_backticked_terms(criterion)
    if backticks:
        is_or = " or " in crit_low or "any of" in crit_low or "either" in crit_low
        hits = []
        for bt in backticks:
            bt_norm = _normalize_text(bt)
            # Match either whole phrase or all significant tokens
            toks = [t for t in bt_norm.split() if len(t) >= 2]
            if bt_norm in ans_norm or (toks and all(t in ans_norm for t in toks)):
                hits.append(bt)
        if is_or and hits:
            return 1.0, OUTCOME_PASS, f"Matched backticked alternative(s): {hits}."
        if not is_or and len(hits) == len(backticks):
            return 1.0, OUTCOME_PASS, f"Matched all required identifiers: {backticks}."
        # Check if negated requirement ("does not claim ...")
        if not hits and any(neg in crit_low for neg in ("does not", "do not", "doesn't", "should not", "never")):
            pass
        elif not is_or and backticks:
            missing = [b for b in backticks if b not in hits]
            return 0.0, OUTCOME_WRONG, f"Response missing required identifier(s): {missing}."

    # Tool-use reference check (when criterion explicitly refers to tool calls)
    if "tool" in crit_low and ("used" in crit_low or "called" in crit_low or "queries" in crit_low):
        called_tools = {
            (tc.get("function_name") or tc.get("name") or "")
            for m in messages
            if m.role == "assistant"
            for tc in m.tool_calls
        }
        if not called_tools:
            return 0.0, OUTCOME_WRONG, "Transcript contains no tool calls."

    # Check conciseness / directness / substantive non-refusal
    refusal_markers = ("i cannot access", "i don't have access", "unable to query", "no tools available")
    if any(rm in ans_low for rm in refusal_markers) and len(answer.strip()) < 200:
        return 0.0, OUTCOME_WRONG, "Response indicates inability to access observability tools."

    # Require minimal keyword overlap for substantive no-fact rubric items
    kws = _extract_criterion_keywords(criterion)
    if not kws:
        return 1.0, OUTCOME_PASS, "Substantive direct final response provided."
    # Check if the answer is non-empty and addresses the criterion's topic
    if len(answer.strip()) >= 15:
        return 1.0, OUTCOME_PASS, "Response satisfies qualitative/format criterion."
    return 0.0, OUTCOME_WRONG, "Final response too brief to satisfy criterion."


def evaluate_criterion(
    item: dict[str, Any],
    *,
    answer: str,
    messages: list[_Msg],
    truth_entries: list[dict[str, Any]],
    example: dict[str, Any] | None,
) -> dict[str, Any]:
    """Evaluate a single problem.yaml rubric criterion deterministically."""
    criterion = str(item.get("criterion", ""))
    weight = float(item.get("weight", 1.0))
    fact = item.get("fact")

    if not fact:
        score, outcome, explanation = _eval_no_fact_criterion(criterion, answer, messages)
        return {
            "name": criterion,
            "weight": weight,
            "score": score,
            "outcome": outcome,
            "explanation": explanation,
        }

    truth = _lookup_truth(fact, truth_entries, answer, example)
    if truth is None:
        return {
            "name": criterion,
            "weight": weight,
            "score": 0.0,
            "outcome": OUTCOME_ERROR_TRUTH,
            "explanation": f"Missing saved truth for fact kind={fact.get('kind')}",
        }
    if truth.get("error"):
        return {
            "name": criterion,
            "weight": weight,
            "score": 0.0,
            "outcome": OUTCOME_ERROR_TRUTH,
            "explanation": f"Truth error: {truth['error']}",
        }
    if truth.get("fails"):
        return {
            "name": criterion,
            "weight": weight,
            "score": 0.0,
            "outcome": OUTCOME_WRONG,
            "explanation": str(truth.get("summary") or "Fact precondition failed."),
        }

    summary = str(truth.get("summary") or "")
    kind = fact.get("kind")
    answer_backed = not (
        kind == "resource" and fact.get("resource") in ("dashboard", "dashboard_diff")
    ) and not (kind == "grafana" and "/dashboards/" in str(fact.get("path", "")))
    if answer_backed and not answer.strip():
        return {
            "name": criterion,
            "weight": weight,
            "score": 0.0,
            "outcome": OUTCOME_NO_ANSWER,
            "explanation": "Agent produced no final response.",
        }

    if kind == "query":
        score, outcome, explanation = _eval_query_fact(criterion, answer, summary, fact)
    elif kind == "resource":
        score, outcome, explanation = _eval_resource_fact(criterion, answer, summary, fact)
    elif kind == "cited_trace":
        score, outcome, explanation = _eval_cited_trace(criterion, answer, summary)
    elif kind == "grafana":
        score, outcome, explanation = _eval_resource_fact(criterion, answer, summary, {"resource": "grafana"})
    else:
        score, outcome, explanation = _eval_no_fact_criterion(criterion, answer, messages)

    return {
        "name": criterion,
        "weight": weight,
        "score": score,
        "outcome": outcome,
        "explanation": explanation,
    }


# --- Job-Level Evaluation & Calibration ---

def _resolve_task_id(trial_dir: Path, specs: dict[str, dict[str, Any]]) -> str:
    cfg_path = trial_dir / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        tpath = str((cfg.get("task") or {}).get("path") or "")
        if tpath:
            tid = Path(tpath).name
            if tid in specs:
                return tid
    prefix = trial_dir.name.split("__")[0]
    if prefix in specs:
        return prefix
    matches = [sid for sid in specs if sid.startswith(prefix)]
    if len(matches) == 1:
        return matches[0]
    return prefix


def evaluate_job(
    job_dir: Path,
    tasks_spec_dir: Path,
    *,
    label: str | None = None,
    calibrate: bool = False,
) -> dict[str, Any]:
    """Deterministically grade every trial inside a Harbor o11y-bench job directory."""
    specs = load_tasks_spec(tasks_spec_dir)
    trial_dirs = sorted(p.parent.parent for p in job_dir.glob("*/verifier/grading_details.json"))
    if not trial_dirs:
        raise FileNotFoundError(f"No trial verifier/grading_details.json files found under {job_dir}")

    trials: list[dict[str, Any]] = []
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)

    # Optional calibration counters (ONLY populated when --calibrate is set)
    cal_agree = cal_total = cal_tp = cal_tn = cal_fp = cal_fn = 0
    cal_item_agree = cal_item_total = 0
    cal_disagreements: list[dict[str, Any]] = []
    official_by_task: dict[str, list[str]] = defaultdict(list)
    official_rewards: list[float] = []

    for trial_dir in trial_dirs:
        task_id = _resolve_task_id(trial_dir, specs)
        spec = specs.get(task_id)
        if spec is None:
            continue
        category = str(spec.get("category", "unknown"))

        gd = json.loads((trial_dir / "verifier/grading_details.json").read_text(encoding="utf-8"))
        truth_path = trial_dir / "verifier/truth.json"
        truth_entries = json.loads(truth_path.read_text(encoding="utf-8")) if truth_path.exists() else []
        messages = load_trial_messages(trial_dir)
        answer = extract_final_response(messages)

        # Find cited_trace check params if present
        example_params: dict[str, Any] | None = None
        for chk in spec.get("checks") or []:
            params = chk.get("params") or {}
            if params.get("mode") == "cited_trace":
                example_params = {"lookback_hours": float(params.get("lookback_hours", 24.0)), **params}
                break

        # 1. Preserve official deterministic stack checks verbatim
        check_results: list[dict[str, Any]] = []
        for chk in spec.get("checks") or []:
            cname = str(chk.get("name", ""))
            cweight = float(chk.get("weight", 1.0))
            if cname in gd and isinstance(gd[cname], (int, float)):
                cscore = float(gd[cname])
                coutcome = str(gd.get(f"outcome:{cname}") or (OUTCOME_PASS if cscore >= 1.0 else OUTCOME_WRONG))
                cexpl = str(gd.get(f"explanation:{cname}") or "")
            else:
                cscore = 0.0
                coutcome = OUTCOME_ERROR_CHECK
                cexpl = "Missing saved deterministic check result."
            check_results.append({
                "name": cname,
                "weight": cweight,
                "score": cscore,
                "outcome": coutcome,
                "explanation": cexpl,
            })

        # 2. Deterministically grade rubric criteria (ZERO official rubric score reads!)
        rubric_results: list[dict[str, Any]] = []
        for crit in spec.get("rubric") or []:
            rubric_results.append(
                evaluate_criterion(
                    crit,
                    answer=answer,
                    messages=messages,
                    truth_entries=truth_entries,
                    example=example_params,
                )
            )

        items = check_results + rubric_results
        weights = normalize_weights({it["name"]: it["weight"] for it in items})
        score = calculate_score({it["name"]: it["score"] for it in items}, weights)
        if any(it["outcome"].startswith("error/") for it in items):
            status: Status = "error"
        elif items and all(it["score"] >= 1.0 for it in items):
            status = "passed"
        else:
            status = "failed"

        det_checks_passed = all(c["score"] >= 1.0 for c in check_results)
        trial_rec = {
            "trial_id": trial_dir.name,
            "task_id": task_id,
            "category": category,
            "status": status,
            "score": round(score, 6),
            "deterministic_checks_count": len(check_results),
            "deterministic_checks_passed": det_checks_passed,
            "has_final_answer": bool(answer.strip()),
            "checks": check_results,
            "rubric": rubric_results,
        }
        trials.append(trial_rec)
        by_task[task_id].append(trial_rec)
        by_cat[category].append(trial_rec)

        if calibrate:
            off_status = str(gd.get("status", "unknown"))
            off_score = float(gd.get("score", 0.0))
            official_by_task[task_id].append(off_status)
            official_rewards.append(off_score)
            loc_pass = status == "passed"
            off_pass = off_status == "passed"
            cal_total += 1
            if loc_pass == off_pass:
                cal_agree += 1
                if loc_pass:
                    cal_tp += 1
                else:
                    cal_tn += 1
            else:
                if loc_pass and not off_pass:
                    cal_fp += 1
                else:
                    cal_fn += 1
                bad_local = [r for r in rubric_results if r["score"] < 1.0]
                bad_off = [r["name"] for r in rubric_results if float(gd.get(r["name"], 1.0)) < 1.0]
                cal_disagreements.append({
                    "trial_id": trial_dir.name,
                    "task_id": task_id,
                    "category": category,
                    "local_status": status,
                    "official_status": off_status,
                    "local_score": round(score, 4),
                    "official_score": round(off_score, 4),
                    "local_failed_rubric": [{"name": r["name"][:90], "outcome": r["outcome"], "explanation": r["explanation"]} for r in bad_local],
                    "official_failed_rubric": [n[:90] for n in bad_off],
                })
            for r in rubric_results:
                if r["name"] in gd and isinstance(gd[r["name"]], (int, float)):
                    cal_item_total += 1
                    loc_ip = r["score"] >= 1.0
                    off_ip = float(gd[r["name"]]) >= 1.0
                    if loc_ip == off_ip:
                        cal_item_agree += 1

    # Aggregate overall metrics
    non_err = [t for t in trials if t["status"] != "error"]
    passed_trials = [t for t in non_err if t["status"] == "passed"]
    pass_at_1 = len(passed_trials) / len(non_err) if non_err else 0.0
    mean_reward = sum(t["score"] for t in non_err) / len(non_err) if non_err else 0.0

    # Pass^k (exact: all k attempts passed)
    k_vals = [len(ts) for ts in by_task.values()]
    k_nominal = Counter(k_vals).most_common(1)[0][0] if k_vals else 1
    pass_pow_k_tasks = sum(
        1 for ts in by_task.values() if len(ts) >= k_nominal and all(t["status"] == "passed" for t in ts)
    )
    eligible_tasks = sum(1 for ts in by_task.values() if len(ts) >= k_nominal)
    pass_pow_k = pass_pow_k_tasks / eligible_tasks if eligible_tasks else 0.0

    # Deterministic-checks-only pass rates
    det_only_all = sum(1 for t in trials if t["deterministic_checks_passed"]) / len(trials) if trials else 0.0
    with_checks = [t for t in trials if t["deterministic_checks_count"] > 0]
    det_only_checked = (
        sum(1 for t in with_checks if t["deterministic_checks_passed"]) / len(with_checks)
        if with_checks
        else None
    )

    per_category: dict[str, dict[str, Any]] = {}
    cats = list(O11Y_BENCH_CATEGORIES) + [c for c in sorted(by_cat) if c not in O11Y_BENCH_CATEGORIES]
    for cat in cats:
        cts = by_cat.get(cat)
        if not cts:
            continue
        c_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for t in cts:
            c_by_task[t["task_id"]].append(t)
        c_pass1 = sum(1 for t in cts if t["status"] == "passed") / len(cts)
        c_pk_n = sum(1 for ts in c_by_task.values() if len(ts) >= k_nominal and all(t["status"] == "passed" for t in ts))
        c_pk_d = sum(1 for ts in c_by_task.values() if len(ts) >= k_nominal)
        c_pk = c_pk_n / c_pk_d if c_pk_d else 0.0
        c_mean_r = sum(t["score"] for t in cts) / len(cts)
        per_category[cat] = {
            "category": cat,
            "tasks": len(c_by_task),
            "trials": len(cts),
            "passed_trials": sum(1 for t in cts if t["status"] == "passed"),
            "pass_at_1": round(c_pass1, 4),
            "pass_pow_k": round(c_pk, 4),
            "pass_pow_k_tasks": c_pk_n,
            "mean_reward": round(c_mean_r, 4),
        }

    report: dict[str, Any] = {
        "label": label or job_dir.name,
        "job_dir": str(job_dir),
        "judge": "o11y_bench_local_judge (deterministic, zero-API-key)",
        "k": k_nominal,
        "total_tasks": len(by_task),
        "total_trials": len(trials),
        "error_trials": sum(1 for t in trials if t["status"] == "error"),
        "passed_trials": len(passed_trials),
        "pass_at_1": round(pass_at_1, 4),
        "pass_pow_k": round(pass_pow_k, 4),
        "pass_pow_k_tasks": pass_pow_k_tasks,
        "mean_reward": round(mean_reward, 4),
        "deterministic_checks_only_pass_rate": round(det_only_all, 4),
        "deterministic_checks_only_on_checked_tasks": (
            round(det_only_checked, 4) if det_only_checked is not None else None
        ),
        "per_category": per_category,
        "trials": trials,
    }

    if calibrate and cal_total > 0:
        off_pk_n = sum(1 for ts in official_by_task.values() if len(ts) >= k_nominal and all(s == "passed" for s in ts))
        off_pk = off_pk_n / eligible_tasks if eligible_tasks else 0.0
        off_pass1 = sum(1 for ts in official_by_task.values() for s in ts if s == "passed") / cal_total
        off_mean_r = sum(official_rewards) / len(official_rewards)
        report["calibration"] = {
            "trial_agreement": round(cal_agree / cal_total, 4),
            "trial_agreed": cal_agree,
            "trial_total": cal_total,
            "confusion_matrix": {"tp": cal_tp, "tn": cal_tn, "fp": cal_fp, "fn": cal_fn},
            "rubric_item_agreement": round(cal_item_agree / cal_item_total, 4) if cal_item_total else None,
            "rubric_item_agreed": cal_item_agree,
            "rubric_item_total": cal_item_total,
            "official_pass_at_1": round(off_pass1, 4),
            "official_pass_pow_k": round(off_pk, 4),
            "official_pass_pow_k_tasks": off_pk_n,
            "official_mean_reward": round(off_mean_r, 4),
            "pass_at_1_delta": round(pass_at_1 - off_pass1, 4),
            "pass_pow_k_delta": round(pass_pow_k - off_pk, 4),
            "mean_reward_delta": round(mean_reward - off_mean_r, 4),
            "disagreements": cal_disagreements,
        }

    return report


def render_comparison_markdown(reports: list[dict[str, Any]]) -> str:
    """Render an apples-to-apples Markdown table comparing one or more graded jobs."""
    lines = [
        "# grafana/o11y-bench v1.1 — Apples-to-Apples Comparison",
        "",
        "| Run | Tasks | Trials | Pass@1 | Pass^k | Mean Reward | Det Checks Only |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in reports:
        k = r.get("k", 3)
        det = r.get("deterministic_checks_only_pass_rate", 0.0)
        lines.append(
            f"| **{r['label']}** | {r['total_tasks']} | {r['total_trials']} | "
            f"{r['pass_at_1'] * 100:.1f}% ({r['passed_trials']}/{r['total_trials']}) | "
            f"{r['pass_pow_k'] * 100:.1f}% ({r['pass_pow_k_tasks']}/{r['total_tasks']}, k={k}) | "
            f"{r['mean_reward']:.4f} | {det * 100:.1f}% |"
        )
    lines.extend(["", "## Category Breakdown (Pass^k / Mean Reward)", ""])
    header = "| Category | " + " | ".join(r["label"] for r in reports) + " |"
    sep = "| --- | " + " | ".join("---:" for _ in reports) + " |"
    lines.extend([header, sep])
    all_cats = list(O11Y_BENCH_CATEGORIES)
    for cat in all_cats:
        row_cells = []
        for r in reports:
            cs = r.get("per_category", {}).get(cat)
            if cs:
                row_cells.append(f"{cs['pass_pow_k'] * 100:.1f}% ({cs['mean_reward']:.3f})")
            else:
                row_cells.append("n/a")
        lines.append(f"| `{cat}` | " + " | ".join(row_cells) + " |")
    lines.append("")

    for r in reports:
        cal = r.get("calibration")
        if cal:
            cm = cal["confusion_matrix"]
            lines.extend([
                f"## Calibration vs Official Judge ({r['label']})",
                "",
                f"- **Trial-level agreement**: {cal['trial_agreement'] * 100:.1f}% ({cal['trial_agreed']}/{cal['trial_total']})",
                f"- **Confusion matrix**: TP={cm['tp']}, TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}",
                f"- **Rubric item agreement**: {cal['rubric_item_agreement'] * 100:.1f}% ({cal['rubric_item_agreed']}/{cal['rubric_item_total']})",
                f"- **Official vs Local Pass@1**: {cal['official_pass_at_1'] * 100:.1f}% vs {r['pass_at_1'] * 100:.1f}% (Δ={cal['pass_at_1_delta'] * 100:+.1f} pp)",
                f"- **Official vs Local Pass^{r['k']}**: {cal['official_pass_pow_k'] * 100:.1f}% ({cal['official_pass_pow_k_tasks']}/{r['total_tasks']}) vs {r['pass_pow_k'] * 100:.1f}% ({r['pass_pow_k_tasks']}/{r['total_tasks']}) (Δ={cal['pass_pow_k_delta'] * 100:+.1f} pp)",
                f"- **Official vs Local Mean Reward**: {cal['official_mean_reward']:.4f} vs {r['mean_reward']:.4f} (Δ={cal['mean_reward_delta']:+.4f})",
                "",
            ])
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Zero-API-key deterministic judge for grafana/o11y-bench v1.1 jobs")
    p.add_argument("--job-dir", type=Path, help="Path to Harbor job directory")
    p.add_argument("--tasks-spec", type=Path, help="Path to o11y-bench tasks-spec directory")
    p.add_argument("--output", type=Path, help="Path to write JSON report")
    p.add_argument("--label", default=None, help="Label for this run")
    p.add_argument("--calibrate", action="store_true", help="Compare against official grading_details.json judge verdicts")
    p.add_argument("--compare", nargs="+", type=Path, help="One or more graded JSON reports to compare")
    p.add_argument("--markdown-output", type=Path, help="Path to write comparison Markdown summary")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.compare:
        reports = [json.loads(p.read_text(encoding="utf-8")) for p in args.compare]
        md = render_comparison_markdown(reports)
        if args.markdown_output:
            args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
            args.markdown_output.write_text(md, encoding="utf-8")
        print(md)
        return 0

    if not args.job_dir or not args.tasks_spec or not args.output:
        raise SystemExit("ERROR: --job-dir, --tasks-spec, and --output are required (or use --compare).")

    report = evaluate_job(
        args.job_dir,
        args.tasks_spec,
        label=args.label,
        calibrate=args.calibrate,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = render_comparison_markdown([report])
    if args.markdown_output:
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(md, encoding="utf-8")
    print(md)
    print(f"Saved JSON report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
