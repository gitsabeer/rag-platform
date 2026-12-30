"""
Dynamic Search Strategy Selector node.

Inspects the query (and intent) to choose the optimal retrieval mode with zero
extra LLM calls:
  - "multi_hop": comparative, cross-document, or multi-question queries -> plan -> retrieve -> reason -> refine
  - "bm25":      exact quoted phrases or identifier/error-code lookups (skips vector embedding)
  - "vector":    broad conceptual/paraphrase questions with no exact codes/numbers
  - "hybrid":    balanced concurrent vector + BM25 + RRF (default for standard factual Q&A)
"""

import re
from typing import Any, Dict

from config.settings import global_config
from rag_graph.state import RAGState

_MULTI_HOP_PATTERNS = (
    re.compile(r"\bcompare\b", re.IGNORECASE),
    re.compile(r"\bcomparison\b", re.IGNORECASE),
    re.compile(r"\bdifference(?:s)?\s+between\b", re.IGNORECASE),
    re.compile(r"\bcontrast\b", re.IGNORECASE),
    re.compile(r"\bvs\.?\b", re.IGNORECASE),
    re.compile(r"\bversus\b", re.IGNORECASE),
    re.compile(r"\bboth\b.+\band\b", re.IGNORECASE),
)

_EXACT_CODE_RE = re.compile(
    r'(?:"[^"]{2,}"|\b[A-Z]{2,}[_\-]\d{2,}\b|\bCVE-\d{4}-\d+\b|\bHTTP\s+[45]\d{2}\b)'
)

_CONCEPTUAL_RE = re.compile(
    r"^\s*(?:explain\s+how|describe\s+how|why\s+does|conceptual\s+overview|what\s+is\s+the\s+purpose\s+of)\b",
    re.IGNORECASE,
)


def choose_search_strategy(query: str, intent: str = "qa") -> tuple[str, str]:
    """Deterministically selects ('hybrid' | 'vector' | 'bm25' | 'multi_hop', reason)."""
    if not global_config.enable_agentic_orchestrator:
        return "hybrid", "agentic_orchestrator_disabled"

    cleaned = (query or "").strip()
    if not cleaned:
        return "hybrid", "empty_query_default"

    if intent == "multi_hop":
        return "multi_hop", "classified_multi_hop_intent"

    # Multiple explicit questions in one prompt
    if cleaned.count("?") >= 2:
        return "multi_hop", "multiple_questions_detected"

    for pat in _MULTI_HOP_PATTERNS:
        if pat.search(cleaned):
            return "multi_hop", f"comparative_pattern:{pat.pattern}"

    # Quoted phrase or structured error/ticket code -> exact BM25 lookup
    if _EXACT_CODE_RE.search(cleaned):
        return "bm25", "exact_phrase_or_identifier_lookup"

    # Broad conceptual question without numbers or uppercase acronyms -> vector search
    has_digits = bool(re.search(r"\d", cleaned))
    has_acronym = bool(re.search(r"\b[A-Z]{2,}\b", cleaned))
    if _CONCEPTUAL_RE.search(cleaned) and not has_digits and not has_acronym:
        return "vector", "broad_conceptual_query"

    return "hybrid", "default_hybrid_rrf"


def select_strategy_node(state: RAGState) -> Dict[str, Any]:
    query = state.get("rewritten_query") or state.get("query", "")
    intent = state.get("intent", "qa")
    strategy, reason = choose_search_strategy(query, intent=intent)

    existing_debug = dict(state.get("debug") or {})
    return {
        "search_strategy": strategy,
        "strategy_reasoning": reason,
        "debug": {
            **existing_debug,
            "search_strategy": {"selected": strategy, "reasoning": reason},
        },
    }
