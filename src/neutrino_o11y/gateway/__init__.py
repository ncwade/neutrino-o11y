"""Text-only Neutrino-2 Observability Gateway."""

from neutrino_o11y.gateway.guardrails import (
    canonical_tool_signature,
    check_dashboard_write,
    check_duplicate_tool_calls,
    check_grounding,
    check_loki_truncation,
)
from neutrino_o11y.gateway.knowledge_base import DEFAULT_CHUNKS, KnowledgeChunk
from neutrino_o11y.gateway.normalizer import (
    extract_text_tool_calls,
    normalize_chat_completion,
    normalize_tool_call,
    repair_json_string,
    strip_thinking,
)
from neutrino_o11y.gateway.proxy import (
    cap_tool_content,
    compact_dashboard_tool_content,
    compact_loki_tool_content,
    compact_prometheus_tool_content,
    compact_tempo_metrics_tool_content,
    compact_tempo_tool_content,
)
from neutrino_o11y.gateway.rag import (
    RAG_MARKER,
    RECOVERY_HINT_MARKER,
    ErrorContext,
    HybridRAGRetriever,
    RetrievalResult,
    detect_error_context,
    detect_tool_message_error,
    detect_trailing_tool_error,
    format_recovery_hint,
    get_first_user_text,
    inject_rag_context,
)
from neutrino_o11y.gateway.trajectory import (
    TrajectoryLogger,
    TrajectoryRecord,
    read_trajectories,
    to_atif_v1_7,
)

__all__ = [
    "DEFAULT_CHUNKS",
    "ErrorContext",
    "HybridRAGRetriever",
    "KnowledgeChunk",
    "RAG_MARKER",
    "RECOVERY_HINT_MARKER",
    "RetrievalResult",
    "TrajectoryLogger",
    "TrajectoryRecord",
    "cap_tool_content",
    "canonical_tool_signature",
    "check_dashboard_write",
    "check_duplicate_tool_calls",
    "check_grounding",
    "check_loki_truncation",
    "compact_dashboard_tool_content",
    "compact_loki_tool_content",
    "compact_prometheus_tool_content",
    "compact_tempo_metrics_tool_content",
    "compact_tempo_tool_content",
    "detect_error_context",
    "detect_tool_message_error",
    "detect_trailing_tool_error",
    "extract_text_tool_calls",
    "format_recovery_hint",
    "get_first_user_text",
    "inject_rag_context",
    "normalize_chat_completion",
    "normalize_tool_call",
    "read_trajectories",
    "repair_json_string",
    "strip_thinking",
    "to_atif_v1_7",
]
