from typing import List, Dict, Any, Optional
from typing_extensions import TypedDict

"""
This state flows through the graph.
Every node reads some keys and writes some keys.
"""


class RAGState(TypedDict, total=False):
    query: str
    rewritten_query: str
    session_id: Optional[str]
    chat_history: List[Dict[str, str]]
    tenant_id: Optional[str]
    user_id: Optional[str]
    user_groups: List[str]
    filters: Dict[str, Any]
    top_k: int
    intent: str
    intent_reasoning: str
    intent_confidence: float
    search_strategy: str  # "hybrid" | "vector" | "bm25" | "multi_hop"
    strategy_reasoning: str
    plan: List[str]
    agent_steps: List[Dict[str, Any]]
    retrieved_chunks: List[Dict[str, Any]]
    retrieval_confidence: float
    confidence_gated: bool
    prompt: str
    context_blocks: List[str]
    citations: List[Dict[str, Any]]
    citations_map: Dict[str, Dict[str, Any]]
    answer: str
    raw_completion: Any
    self_check_passed: bool
    needs_rerun: bool
    reasoning: str
    self_check_confidence: float
    fallback_count: int
    debug: Dict[str, Any]
