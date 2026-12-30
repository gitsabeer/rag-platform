"""
Multi-Step Agentic Reasoning node (`plan -> retrieve -> reason -> refine`).

Decomposes complex/comparative queries into focused sub-queries, executes bounded
multi-hop retrieval across them, refines low-confidence hops once when needed,
and merges deduplicated evidence chunks for grounded answer synthesis.
"""

import json
import re
from typing import Any, Dict, List

from config.settings import global_config
from llm_gateway.router import LLMGateway
from observability.tracing import trace_stage
from rag_graph.state import RAGState
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.models import ChatMessage, ChatRequest, RetrieveRequest
from shared.logger_util import get_logger

logger = get_logger(__name__)

_PLAN_SYSTEM_PROMPT = (
    "You are a search query planner for an enterprise RAG system. "
    "Break the user's complex or comparative question into 2 to {max_steps} concise, "
    "independent sub-queries that each target one fact or document. "
    "Preserve exact acronyms and numbers. "
    'Return ONLY JSON: {{"sub_queries": ["..."], "reasoning": "..."}}.'
)

_REFINE_SYSTEM_PROMPT = (
    "You are a search refinement assistant. The previous sub-query returned weak results. "
    "Rewrite it into a shorter, cleaner keyword-focused search query preserving exact terms. "
    "Return ONLY the refined query text."
)


def _fallback_decompose(query: str, max_steps: int) -> List[str]:
    """Deterministic fallback decomposer when LLM planning fails or returns non-JSON."""
    cleaned = (query or "").strip()
    if not cleaned:
        return []

    # 1. Multiple explicit questions separated by '?'
    if cleaned.count("?") >= 2:
        parts = [p.strip() + "?" for p in cleaned.split("?") if p.strip()]
        if len(parts) >= 2:
            return parts[:max_steps]

    # 2. Comparative patterns: "compare X and Y", "difference between X and Y", "X vs Y"
    vs_match = re.split(r"\b(?:vs\.?|versus)\b", cleaned, flags=re.IGNORECASE)
    if len(vs_match) >= 2:
        parts = [p.strip(" ?.,") for p in vs_match if p.strip(" ?.,")]
        if len(parts) >= 2:
            return parts[:max_steps]

    cmp_match = re.match(
        r"^(?:compare|contrast|what\s+is\s+the\s+difference\s+between|differences?\s+between)\s+(.+?)\s+and\s+(.+?)[\?\.]*$",
        cleaned,
        flags=re.IGNORECASE,
    )
    if cmp_match:
        left = cmp_match.group(1).strip()
        right = cmp_match.group(2).strip()
        if left and right:
            return [f"What are the details of {left}?", f"What are the details of {right}?"][:max_steps]

    return [cleaned]


def plan_subqueries(
    query: str,
    llm_gateway: LLMGateway,
    max_steps: int = 3,
) -> tuple[List[str], str]:
    """Uses LLMGateway to decompose a complex query into sub-queries with safe fallback."""
    capped = max(2, int(max_steps))
    try:
        resp = llm_gateway.chat(
            ChatRequest(
                messages=[
                    ChatMessage(
                        role="system",
                        content=_PLAN_SYSTEM_PROMPT.format(max_steps=capped),
                    ),
                    ChatMessage(role="user", content=f"Query: {query}"),
                ],
                temperature=0.0,
            ),
            use_case="planning",
        )
        raw = (getattr(resp, "content", "") or "").strip()
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        parsed = json.loads(match.group() if match else raw)
        raw_sub = parsed.get("sub_queries")
        if isinstance(raw_sub, list):
            sub_queries = [str(q).strip() for q in raw_sub if str(q).strip()]
            if sub_queries:
                return sub_queries[:capped], str(parsed.get("reasoning") or "llm_plan")
    except Exception as exc:
        logger.warning(f"LLM query planning failed ({exc}); using deterministic decomposition.")

    return _fallback_decompose(query, max_steps=capped), "heuristic_decomposition"


def _refine_subquery(sub_query: str, original_query: str, llm_gateway: LLMGateway) -> str:
    try:
        resp = llm_gateway.chat(
            ChatRequest(
                messages=[
                    ChatMessage(role="system", content=_REFINE_SYSTEM_PROMPT),
                    ChatMessage(
                        role="user",
                        content=f"Original question: {original_query}\nWeak sub-query: {sub_query}",
                    ),
                ],
                temperature=0.0,
            ),
            use_case="rewrite",
        )
        refined = (getattr(resp, "content", "") or "").strip().strip('"')
        if refined and refined.lower() != sub_query.lower():
            return refined
    except Exception as exc:
        logger.warning(f"Sub-query refinement failed: {exc}")
    return sub_query


def multi_step_retrieve_node(
    state: RAGState,
    llm_gateway: LLMGateway,
    retriever: HybridRetriever,
    max_steps: int | None = None,
) -> Dict[str, Any]:
    """
    Executes plan -> retrieve -> reason -> refine across up to `max_steps` sub-queries,
    merging and deduplicating chunks across hops for grounded multi-hop synthesis.
    """
    query = state.get("rewritten_query") or state.get("query", "")
    steps_limit = max_steps or global_config.agent_max_steps
    top_k = int(state.get("top_k") or global_config.default_top_k)
    min_conf = float(global_config.min_retrieval_confidence)

    existing_debug = dict(state.get("debug") or {})
    stage_latencies = dict(existing_debug.get("stage_latencies") or {})

    with trace_stage("multi_step_retrieval", {"tenant_id": state.get("tenant_id")}) as timer:
        sub_queries, plan_reason = plan_subqueries(query, llm_gateway, max_steps=steps_limit)
        if not sub_queries:
            sub_queries = [query]

        merged_by_id: Dict[str, Dict[str, Any]] = {}
        agent_steps: List[Dict[str, Any]] = []
        step_confidences: List[float] = []
        per_hop_k = max(2, min(top_k, 4))

        for step_idx, sub_q in enumerate(sub_queries, start=1):
            req = RetrieveRequest(
                query=sub_q,
                filters=state.get("filters", {}),
                user_id=state.get("user_id"),
                user_groups=state.get("user_groups", []),
                tenant_id=state.get("tenant_id"),
                top_k=per_hop_k,
                strategy="hybrid",
            )
            res = retriever.retrieve(req)
            used_query = sub_q
            refined = False

            # Reason & refine once if this hop yielded weak evidence
            if (not res.chunks or res.confidence < min_conf) and min_conf > 0.0:
                refined_q = _refine_subquery(sub_q, query, llm_gateway)
                if refined_q != sub_q:
                    refined = True
                    used_query = refined_q
                    res = retriever.retrieve(req.model_copy(update={"query": refined_q}))

            step_confidences.append(float(res.confidence))
            agent_steps.append(
                {
                    "step": step_idx,
                    "sub_query": sub_q,
                    "query_executed": used_query,
                    "refined": refined,
                    "chunks_found": len(res.chunks),
                    "confidence": round(float(res.confidence), 4),
                }
            )

            for chunk in res.chunks:
                ch_dict = chunk.model_dump()
                cid = ch_dict.get("chunk_id") or f"hop{step_idx}_{len(merged_by_id)}"
                existing = merged_by_id.get(cid)
                if existing is None or float(ch_dict.get("score", 0.0)) > float(existing.get("score", 0.0)):
                    merged_by_id[cid] = ch_dict

    stage_latencies["retrieval"] = timer.duration_ms
    merged_chunks = sorted(
        merged_by_id.values(),
        key=lambda c: float(c.get("score", 0.0)),
        reverse=True,
    )[: max(top_k, per_hop_k * len(sub_queries))]

    # Aggregated confidence: average of steps that found evidence (or max step confidence if none)
    positive_confs = [c for c in step_confidences if c > 0.0]
    if merged_chunks and positive_confs:
        agg_confidence = round(sum(positive_confs) / len(positive_confs), 4)
    elif step_confidences:
        agg_confidence = round(max(step_confidences), 4)
    else:
        agg_confidence = 0.0

    return {
        "plan": sub_queries,
        "agent_steps": agent_steps,
        "retrieved_chunks": merged_chunks,
        "retrieval_confidence": agg_confidence,
        "debug": {
            **existing_debug,
            "stage_latencies": stage_latencies,
            "agentic_plan": {
                "reasoning": plan_reason,
                "sub_queries": sub_queries,
                "steps": agent_steps,
            },
        },
    }
