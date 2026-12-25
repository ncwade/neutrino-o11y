"""Zero-API-key local BM25 + bigram/keyword hybrid RAG retriever with dynamic error recovery."""

from __future__ import annotations

import copy
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Sequence

from neutrino_o11y.gateway.knowledge_base import DEFAULT_CHUNKS, KnowledgeChunk

_TOKEN_RE = re.compile(r"[a-z0-9_]+")

_ERROR_INDICATORS = (
    "error",
    "parse error",
    "syntax error",
    "invalid",
    "not found",
    "unknown metric",
    "no such",
    "unknown function",
    "bad_data",
    "unexpected",
    "failed",
    "exception",
    "mismatch",
    "validation error",
    "missing required",
    "empty result",
    "no data",
    "no logs",
    "no traces",
    "\"result\": []",
    "\"result\":[]",
    "\"traces\": []",
    "\"traces\":[]",
    "\"values\": []",
    "\"status\": \"error\"",
    "\"status\":\"error\"",
)

_DOMAIN_HINTS: dict[str, tuple[str, ...]] = {
    "promql": ("promql", "prometheus", "query_prometheus", "metric", "histogram", "rate(", "irate(", "increase(", "latency", "p99", "p95"),
    "logql": ("logql", "loki", "query_loki", "count_over_time", "logfmt", "| json", "unwrap", "log"),
    "traceql": ("traceql", "tempo", "search_traces", "get_trace", "trace", "span", "status=error", "duration"),
    "dashboard": ("dashboard", "update_dashboard", "get_dashboard", "gridpos", "panel", "fieldconfig", "threshold", "templating"),
    "mcp": ("list_datasources", "list_prometheus", "list_loki", "incident", "rca", "root cause", "triage", "alert"),
}

RAG_MARKER = "[Observability Reference Context]"
RECOVERY_HINT_MARKER = "[O11y Recovery Hint]"


@dataclass(frozen=True)
class ErrorContext:
    """Detected error or empty-result signal from recent tool outputs."""

    is_error: bool
    summary: str = ""
    domains: tuple[str, ...] = field(default_factory=tuple)
    matched_patterns: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class RetrievalResult:
    """Single scored knowledge chunk."""

    chunk: KnowledgeChunk
    score: float
    reason: str = "hybrid"


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _bigrams(tokens: list[str]) -> list[str]:
    if len(tokens) < 2:
        return []
    return [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]


def _extract_message_text(msg: dict[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return " ".join(parts)
    return ""


def _infer_domains(text: str) -> list[str]:
    lower = text.lower()
    matched: list[str] = []
    for domain, hints in _DOMAIN_HINTS.items():
        if any(hint in lower for hint in hints):
            matched.append(domain)
    return matched


def detect_error_context(
    messages: Sequence[dict[str, Any]],
    chunks: Sequence[KnowledgeChunk] = DEFAULT_CHUNKS,
) -> ErrorContext:
    """Inspect the latest tool message(s) for errors or empty query results."""
    tool_msgs = [m for m in messages if m.get("role") == "tool"]
    if not tool_msgs:
        return ErrorContext(is_error=False)

    # Check the most recent tool message (and the preceding one if multiple calls happened in parallel).
    recent = tool_msgs[-2:]
    combined = "\n".join(_extract_message_text(m) for m in recent).strip()
    lower = combined.lower()

    # Check tool names if available.
    tool_names = " ".join(str(m.get("name", "")) for m in recent)
    domains = _infer_domains(f"{tool_names}\n{combined}")

    # Also detect bare empty JSON arrays or {"data": {"result": []}}.
    is_bare_empty = lower.strip() in {"[]", "{}", "null", "none"}
    matched_indicators = [ind for ind in _ERROR_INDICATORS if ind in lower]
    matched_patterns: list[str] = []
    for chunk in chunks:
        for pat in chunk.error_patterns:
            if pat in lower and pat not in matched_patterns:
                matched_patterns.append(pat)

    is_err = bool(matched_indicators or matched_patterns or is_bare_empty)
    if not is_err:
        return ErrorContext(is_error=False, domains=tuple(domains))

    summary_text = combined[:240].replace("\n", " ")
    return ErrorContext(
        is_error=True,
        summary=summary_text,
        domains=tuple(domains),
        matched_patterns=tuple(matched_patterns or matched_indicators[:4]),
    )


class HybridRAGRetriever:
    """Local BM25 + bigram + keyword hybrid retriever with error-recovery boosting."""

    def __init__(
        self,
        chunks: Sequence[KnowledgeChunk] = DEFAULT_CHUNKS,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        bigram_weight: float = 0.8,
        keyword_weight: float = 1.2,
        recovery_boost: float = 3.0,
    ) -> None:
        self.chunks: tuple[KnowledgeChunk, ...] = tuple(chunks)
        self.k1 = k1
        self.b = b
        self.bigram_weight = bigram_weight
        self.keyword_weight = keyword_weight
        self.recovery_boost = recovery_boost

        self._doc_tokens: list[list[str]] = []
        self._doc_tfs: list[Counter[str]] = []
        self._doc_bigrams: list[set[str]] = []
        self._doc_keywords: list[set[str]] = []
        self._doc_lens: list[int] = []
        self._idf: dict[str, float] = {}

        n_docs = len(self.chunks)
        df: Counter[str] = Counter()
        for chunk in self.chunks:
            text = f"{chunk.title} {chunk.domain} {' '.join(chunk.keywords)} {chunk.content}"
            tokens = _tokenize(text)
            self._doc_tokens.append(tokens)
            tf = Counter(tokens)
            self._doc_tfs.append(tf)
            self._doc_bigrams.append(set(_bigrams(tokens)))
            self._doc_keywords.append({kw.lower() for kw in chunk.keywords})
            self._doc_lens.append(len(tokens))
            for tok in tf:
                df[tok] += 1

        self._avgdl = (sum(self._doc_lens) / n_docs) if n_docs else 1.0
        for tok, freq in df.items():
            # Standard BM25 IDF with +1 smoothing to stay non-negative on small corpora.
            self._idf[tok] = math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))

    def _bm25_score(self, doc_idx: int, query_tokens: list[str]) -> float:
        tf = self._doc_tfs[doc_idx]
        dl = self._doc_lens[doc_idx] or 1
        score = 0.0
        for tok in query_tokens:
            freq = tf.get(tok, 0)
            if freq == 0:
                continue
            idf = self._idf.get(tok, 0.0)
            denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
            score += idf * (freq * (self.k1 + 1.0)) / denom
        return score

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 4,
        error_context: ErrorContext | None = None,
        min_score: float = 0.2,
    ) -> list[RetrievalResult]:
        """Rank chunks using BM25 + bigram overlap + keyword match + error recovery boosts."""
        if not self.chunks or top_k <= 0:
            return []

        q_lower = query.lower()
        q_tokens = _tokenize(q_lower)
        q_bigrams = set(_bigrams(q_tokens))
        q_domains = set(_infer_domains(q_lower))
        if error_context and error_context.domains:
            q_domains.update(error_context.domains)

        err_lower = error_context.summary.lower() if (error_context and error_context.is_error) else ""
        err_patterns = set(error_context.matched_patterns) if error_context else set()

        scored: list[RetrievalResult] = []
        for idx, chunk in enumerate(self.chunks):
            bm25 = self._bm25_score(idx, q_tokens)
            bg_overlap = len(q_bigrams & self._doc_bigrams[idx]) * self.bigram_weight
            kw_hits = sum(1 for kw in self._doc_keywords[idx] if kw in q_lower)
            kw_score = kw_hits * self.keyword_weight
            domain_bonus = 0.7 if chunk.domain in q_domains else 0.0

            rec_bonus = 0.0
            reason = "hybrid"
            if error_context and error_context.is_error and chunk.is_recovery:
                pat_hits = sum(
                    1
                    for pat in chunk.error_patterns
                    if pat in err_lower or pat in err_patterns
                )
                if pat_hits > 0:
                    rec_bonus = self.recovery_boost + 1.5 * pat_hits
                    reason = "error_recovery"
                else:
                    rec_bonus = self.recovery_boost * 0.45
                    reason = "error_recovery_general"

            total = bm25 + bg_overlap + kw_score + domain_bonus + rec_bonus
            if total >= min_score or reason == "error_recovery":
                scored.append(RetrievalResult(chunk=chunk, score=round(total, 4), reason=reason))

        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]

    def retrieve_for_first_user(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        top_k: int = 4,
    ) -> list[RetrievalResult]:
        """Deterministically retrieve chunks using ONLY the first user message."""
        first_user = get_first_user_text(messages)
        if not first_user:
            return []
        return self.retrieve(first_user, top_k=top_k, error_context=None)

    def retrieve_for_messages(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        top_k: int = 4,
    ) -> tuple[list[RetrievalResult], ErrorContext]:
        """Build a focused query from user request + latest tool context and retrieve chunks."""
        error_ctx = detect_error_context(messages, self.chunks)

        query_parts: list[str] = []
        for msg in messages:
            role = msg.get("role")
            if role == "user":
                query_parts.append(_extract_message_text(msg))
        # Append recent tool names & text (truncated) so syntax/recovery chunks surface accurately.
        for msg in messages[-3:]:
            if msg.get("role") == "tool":
                tname = msg.get("name", "")
                if tname:
                    query_parts.append(str(tname))
                query_parts.append(_extract_message_text(msg)[:400])
            elif msg.get("role") == "assistant" and msg.get("tool_calls"):
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    query_parts.append(f"{fn.get('name', '')} {str(fn.get('arguments', ''))[:200]}")

        query = "\n".join(p for p in query_parts if p).strip()
        if not query:
            # Fallback to discovery-first chunk when conversation has no user content yet.
            return [], error_ctx

        results = self.retrieve(query, top_k=top_k, error_context=error_ctx)
        return results, error_ctx


def detect_trailing_tool_error(
    messages: Sequence[dict[str, Any]],
    chunks: Sequence[KnowledgeChunk] = DEFAULT_CHUNKS,
) -> tuple[int | None, ErrorContext]:
    """Inspect ONLY the trailing message if it is a tool message for errors/empty results."""
    if not messages or messages[-1].get("role") != "tool":
        return None, ErrorContext(is_error=False)

    idx = len(messages) - 1
    msg = messages[idx]
    text = _extract_message_text(msg).strip()
    lower = text.lower()
    tool_name = str(msg.get("name", ""))
    domains = _infer_domains(f"{tool_name}\n{text}")

    is_bare_empty = lower in {"[]", "{}", "null", "none"}
    matched_indicators = [ind for ind in _ERROR_INDICATORS if ind in lower]
    matched_patterns: list[str] = []
    for chunk in chunks:
        for pat in chunk.error_patterns:
            if pat in lower and pat not in matched_patterns:
                matched_patterns.append(pat)

    is_err = bool(matched_indicators or matched_patterns or is_bare_empty)
    if not is_err:
        return idx, ErrorContext(is_error=False, domains=tuple(domains))

    return idx, ErrorContext(
        is_error=True,
        summary=text[:240].replace("\n", " "),
        domains=tuple(domains),
        matched_patterns=tuple(matched_patterns or matched_indicators[:4]),
    )


def get_first_user_text(messages: Sequence[dict[str, Any]]) -> str:
    """Return text from ONLY the first user message so system RAG stays prefix-stable."""
    for msg in messages:
        if msg.get("role") == "user":
            return _extract_message_text(msg).strip()
    return ""


def format_rag_context(
    results: Sequence[RetrievalResult],
    *,
    error_context: ErrorContext | None = None,
    max_chars: int = 2400,
    max_tokens: int | None = None,
) -> str:
    """Format retrieved chunks into a compact block respecting strict character/token budgets."""
    if not results:
        return ""

    effective_max_chars = max_chars
    if max_tokens is not None:
        effective_max_chars = min(effective_max_chars, max(0, max_tokens * 4))
    if effective_max_chars <= 0:
        return ""

    header = f"{RAG_MARKER}"
    if error_context and error_context.is_error:
        header += "\nNote: Previous tool call returned an error or empty result. Prioritize recovery steps below."

    parts: list[str] = [header]
    used = len(header)

    for res in results:
        block = f"\n### {res.chunk.title}\n{res.chunk.content}"
        if used + len(block) <= effective_max_chars:
            parts.append(block)
            used += len(block)
        elif used + len(f"\n### {res.chunk.title}\n") + 60 <= effective_max_chars:
            remaining = effective_max_chars - used - len(f"\n### {res.chunk.title}\n") - 3
            if remaining > 40:
                parts.append(f"\n### {res.chunk.title}\n{res.chunk.content[:remaining].rstrip()}...")
            break
        else:
            break

    if len(parts) == 1:
        return ""
    return "\n".join(parts)[:effective_max_chars]


def _strip_existing_marker_block(text: str, marker: str) -> str:
    idx = text.find(marker)
    if idx == -1:
        return text
    return text[:idx].rstrip()


def _strip_existing_rag_block(text: str) -> str:
    return _strip_existing_marker_block(text, RAG_MARKER)


def format_recovery_hint(
    results: Sequence[RetrievalResult],
    *,
    max_chars: int = 700,
    max_tokens: int | None = None,
) -> str:
    """Format a compact, token-budgeted recovery hint for appending to a trailing tool error."""
    if not results:
        return ""
    effective_max_chars = max_chars
    if max_tokens is not None:
        effective_max_chars = min(effective_max_chars, max(0, max_tokens * 4))
    if effective_max_chars <= 0:
        return ""

    header = f"{RECOVERY_HINT_MARKER} Tool call returned an error or empty result. Recovery steps:"
    parts: list[str] = [header]
    used = len(header)
    for res in results:
        block = f"\n- {res.chunk.title}: {res.chunk.content}"
        if used + len(block) <= effective_max_chars:
            parts.append(block)
            used += len(block)
        elif effective_max_chars - used > 80:
            remaining = effective_max_chars - used - len(f"\n- {res.chunk.title}: ") - 3
            if remaining > 40:
                parts.append(f"\n- {res.chunk.title}: {res.chunk.content[:remaining].rstrip()}...")
            break
        else:
            break

    if len(parts) == 1:
        return ""
    return "\n".join(parts)[:effective_max_chars]


def _append_hint_to_message(msg: dict[str, Any], hint_block: str) -> None:
    """Idempotently append recovery hint to a trailing tool message (str or list content)."""
    content = msg.get("content")
    if isinstance(content, str):
        base = _strip_existing_marker_block(content, RECOVERY_HINT_MARKER)
        msg["content"] = f"{base}\n\n{hint_block}" if base else hint_block
    elif isinstance(content, list):
        cleaned = [
            p
            for p in content
            if not (isinstance(p, dict) and RECOVERY_HINT_MARKER in str(p.get("text", "")))
        ]
        cleaned.append({"type": "text", "text": hint_block})
        msg["content"] = cleaned
    else:
        msg["content"] = hint_block


def inject_rag_context(
    messages: Sequence[dict[str, Any]],
    retriever: HybridRAGRetriever,
    *,
    top_k: int = 4,
    max_chars: int = 2400,
    max_tokens: int | None = None,
    recovery_top_k: int = 2,
    recovery_max_chars: int = 700,
) -> tuple[list[dict[str, Any]], list[RetrievalResult], ErrorContext]:
    """Prefix-stable RAG injection for KV-cache reuse.

    1. Initial RAG context is computed deterministically from ONLY the first user
       message and placed in the system/developer message, keeping the system prefix
       byte-for-byte identical across every turn of a conversation.
    2. When the trailing tool message contains an error or empty result, a compact
       ``[O11y Recovery Hint]`` block is appended ONLY to that trailing tool message
       (never mutating ``system`` or earlier turns ``0..N-1``).
    """
    cloned = [copy.deepcopy(m) for m in messages]
    results = retriever.retrieve_for_first_user(cloned, top_k=top_k)
    block = format_rag_context(
        results,
        error_context=None,
        max_chars=max_chars,
        max_tokens=max_tokens,
    )

    if block:
        injected_system = False
        for msg in cloned:
            if msg.get("role") in ("system", "developer"):
                existing = msg.get("content")
                if isinstance(existing, str):
                    base = _strip_existing_rag_block(existing)
                    msg["content"] = f"{base}\n\n{block}" if base else block
                elif isinstance(existing, list):
                    cleaned_parts = [
                        p
                        for p in existing
                        if not (isinstance(p, dict) and RAG_MARKER in str(p.get("text", "")))
                    ]
                    cleaned_parts.append({"type": "text", "text": block})
                    msg["content"] = cleaned_parts
                else:
                    msg["content"] = block
                injected_system = True
                break
        if not injected_system:
            cloned.insert(0, {"role": "system", "content": block})

    trailing_idx, error_ctx = detect_trailing_tool_error(cloned, retriever.chunks)
    if trailing_idx is not None and error_ctx.is_error:
        trailing_msg = cloned[trailing_idx]
        tname = str(trailing_msg.get("name", ""))
        ttext = _extract_message_text(trailing_msg)[:400]
        rec_query = "\n".join(p for p in (get_first_user_text(cloned), tname, ttext) if p)
        rec_results = retriever.retrieve(rec_query, top_k=recovery_top_k, error_context=error_ctx)
        # Prefer actual recovery chunks when available.
        hint_block = format_recovery_hint(rec_results, max_chars=recovery_max_chars)
        if hint_block:
            _append_hint_to_message(trailing_msg, hint_block)
            seen_ids = {r.chunk.id for r in results}
            results = list(results) + [r for r in rec_results if r.chunk.id not in seen_ids]

    return cloned, results, error_ctx
