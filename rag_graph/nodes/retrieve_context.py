from typing import Dict, Any

from config.settings import global_config
from observability.tracing import trace_stage
from rag_graph.state import RAGState
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.models import RetrieveRequest
from shared.logger_util import get_logger

logger = get_logger(__name__)


def retrieve_context_node(state: RAGState, retriever: HybridRetriever) -> Dict[str, Any]:
    """
    Retrieves context for the query using the hybrid retriever and records retrieval latency.
    """
    query = state.get("rewritten_query", state.get("query", ""))
    existing_debug = dict(state.get("debug") or {})
    stage_latencies = dict(existing_debug.get("stage_latencies") or {})

    raw_strategy = state.get("search_strategy", "hybrid")
    resolved_strategy = raw_strategy if raw_strategy in {"hybrid", "vector", "bm25"} else "hybrid"

    req = RetrieveRequest(
        query=query,
        filters=state.get("filters", {}),
        user_id=state.get("user_id"),
        user_groups=state.get("user_groups", []),
        tenant_id=state.get("tenant_id"),
        top_k=state.get("top_k", global_config.default_top_k),
        strategy=resolved_strategy,
    )

    try:
        with trace_stage("retrieval", {"tenant_id": req.tenant_id}) as timer:
            result = retriever.retrieve(req)

        stage_latencies["retrieval"] = timer.duration_ms
        chunks_as_dicts = [chunk.model_dump() for chunk in result.chunks]
        return {
            "retrieved_chunks": chunks_as_dicts,
            "retrieval_confidence": result.confidence,
            "debug": {
                **existing_debug,
                "retrieval": result.debug,
                "stage_latencies": stage_latencies,
            },
        }
    except Exception as exc:
        logger.error(f"retrieve_context_node failed for query='{query}': {exc}", exc_info=True)
        return {
            "retrieved_chunks": [],
            "retrieval_confidence": 0.0,
            "debug": {**existing_debug, "retrieval_error": str(exc)},
        }
