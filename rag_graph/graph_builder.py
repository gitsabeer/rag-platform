from typing import Callable, Dict, Optional
from langgraph.graph import StateGraph, END

from config.settings import global_config
from llm_gateway.router import LLMGateway
from rag_graph.nodes import (
    build_prompt_node,
    classify_intent_node,
    fallback_logic_node,
    generate_answer_node,
    multi_step_retrieve_node,
    retrieve_context_node,
    rewrite_query_node,
    select_strategy_node,
    self_check_node,
)
from rag_graph.prompts import PromptRegistry
from rag_graph.state import RAGState
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.models import ChatMessage, ChatRequest

DEFAULT_ABSTENTION_MESSAGE = "Not found in the provided context."


def should_gate_confidence(
    state: RAGState,
    threshold: Optional[float] = None,
) -> bool:
    """
    Returns True when confidence gating is enabled and either no chunks survived
    filtering or retrieval confidence is below the configured threshold.
    """
    if not global_config.enable_confidence_gate:
        return False
    resolved_threshold = (
        threshold if threshold is not None else global_config.min_retrieval_confidence
    )
    if resolved_threshold <= 0.0:
        return False

    chunks = state.get("retrieved_chunks") or []
    confidence = float(state.get("retrieval_confidence", 0.0))
    return (not chunks) or (confidence < resolved_threshold)


def _confidence_gate_node(
    state: RAGState,
    low_confidence_fallback: Optional[Callable[[RAGState], str]] = None,
    threshold: Optional[float] = None,
) -> dict:
    resolved_threshold = (
        threshold if threshold is not None else global_config.min_retrieval_confidence
    )
    confidence = float(state.get("retrieval_confidence", 0.0))
    existing_debug = dict(state.get("debug") or {})

    if low_confidence_fallback is not None:
        try:
            fallback_answer = str(low_confidence_fallback(state))
            action = "fallback_tool"
        except Exception as exc:
            fallback_answer = DEFAULT_ABSTENTION_MESSAGE
            action = f"fallback_error: {exc}"
    else:
        fallback_answer = DEFAULT_ABSTENTION_MESSAGE
        action = "abstain"

    return {
        "answer": fallback_answer,
        "citations": [],
        "context_blocks": [],
        "self_check_passed": True,
        "needs_rerun": False,
        "confidence_gated": True,
        "debug": {
            **existing_debug,
            "confidence_gate": {
                "triggered": True,
                "confidence": confidence,
                "threshold": resolved_threshold,
                "action": action,
            },
        },
    }


def _summarize_node(
    state: RAGState,
    llm_gateway: LLMGateway,
    retriever: HybridRetriever,
    prompt_registry: PromptRegistry,
    min_confidence: Optional[float] = None,
) -> dict:
    """Retrieves relevant chunks and produces a concise grounded summary."""
    retrieval_update = retrieve_context_node(state, retriever)
    merged_state = {**state, **retrieval_update}
    chunks = merged_state.get("retrieved_chunks", [])
    if not chunks or should_gate_confidence(merged_state, threshold=min_confidence):
        return {
            **retrieval_update,
            "answer": DEFAULT_ABSTENTION_MESSAGE,
            "citations": [],
            "confidence_gated": True,
        }

    prompt_update = build_prompt_node({**merged_state, "intent": "summarize"}, prompt_registry)
    try:
        resp = llm_gateway.chat(
            ChatRequest(
                messages=[
                    ChatMessage(role="system", content="You summarize retrieved documents accurately."),
                    ChatMessage(role="user", content=prompt_update["prompt"]),
                ],
                temperature=0.0,
            ),
            use_case="summarization",
        )
        answer = resp.content
    except Exception:
        answer = "Error generating summary."

    return {
        **retrieval_update,
        **prompt_update,
        "answer": answer,
    }


def _tool_use_node(state: RAGState, tools: Optional[Dict[str, Callable[[RAGState], str]]]) -> dict:
    if not tools:
        return {"answer": "No external tools are registered for this request."}
    # Invoke the first registered tool handler if a single dispatcher is registered
    tool_fn = tools.get("default") or next(iter(tools.values()))
    try:
        return {"answer": str(tool_fn(state))}
    except Exception as exc:
        return {"answer": f"Tool execution failed: {exc}"}


def build_rag_graph(
    llm_gateway: LLMGateway,
    retriever: HybridRetriever,
    prompt_registry: PromptRegistry,
    max_retries: int = 1,
    tools: Optional[Dict[str, Callable[[RAGState], str]]] = None,
    min_confidence: Optional[float] = None,
    low_confidence_fallback: Optional[Callable[[RAGState], str]] = None,
):
    """
    Builds the RAG LangGraph workflow with intent routing, retrieval,
    confidence gating, prompt fusion, answer generation, grounding self-check,
    and bounded retries.
    """
    workflow = StateGraph(RAGState)

    workflow.add_node("classify_intent", lambda state: classify_intent_node(state, llm_gateway, prompt_registry))
    workflow.add_node("rewrite_query", lambda state: rewrite_query_node(state, llm_gateway, prompt_registry))
    workflow.add_node("select_strategy", select_strategy_node)
    workflow.add_node("retrieve_context", lambda state: retrieve_context_node(state, retriever))
    workflow.add_node(
        "multi_step_retrieve",
        lambda state: multi_step_retrieve_node(state, llm_gateway, retriever),
    )
    workflow.add_node(
        "confidence_gate",
        lambda state: _confidence_gate_node(
            state,
            low_confidence_fallback=low_confidence_fallback,
            threshold=min_confidence,
        ),
    )
    workflow.add_node("build_prompt", lambda state: build_prompt_node(state, prompt_registry))
    workflow.add_node("generate_answer", lambda state: generate_answer_node(state, llm_gateway, prompt_registry))
    workflow.add_node("self_check", lambda state: self_check_node(state, llm_gateway, prompt_registry))
    workflow.add_node("fallback", lambda state: fallback_logic_node(state, llm_gateway, prompt_registry))
    workflow.add_node(
        "summarize",
        lambda state: _summarize_node(
            state, llm_gateway, retriever, prompt_registry, min_confidence=min_confidence
        ),
    )
    workflow.add_node("tool_use", lambda state: _tool_use_node(state, tools))

    workflow.set_entry_point("classify_intent")

    workflow.add_conditional_edges(
        "classify_intent",
        lambda state: state.get("intent", "qa"),
        {
            "qa": "rewrite_query",
            "search": "rewrite_query",
            "summarize": "summarize",
            "tool": "tool_use",
        },
    )

    workflow.add_edge("rewrite_query", "select_strategy")
    workflow.add_conditional_edges(
        "select_strategy",
        lambda state: (
            "multi_step_retrieve"
            if state.get("search_strategy") == "multi_hop"
            else "retrieve_context"
        ),
        {
            "multi_step_retrieve": "multi_step_retrieve",
            "retrieve_context": "retrieve_context",
        },
    )
    workflow.add_edge("summarize", END)
    workflow.add_edge("tool_use", END)
    workflow.add_edge("confidence_gate", END)

    _gate_route = lambda state: (
        "confidence_gate"
        if should_gate_confidence(state, threshold=min_confidence)
        else "build_prompt"
    )
    _gate_map = {
        "confidence_gate": "confidence_gate",
        "build_prompt": "build_prompt",
    }
    workflow.add_conditional_edges("retrieve_context", _gate_route, _gate_map)
    workflow.add_conditional_edges("multi_step_retrieve", _gate_route, _gate_map)

    workflow.add_edge("build_prompt", "generate_answer")
    workflow.add_edge("generate_answer", "self_check")

    workflow.add_conditional_edges(
        "self_check",
        lambda state: (
            "fallback"
            if state.get("needs_rerun", False) and state.get("fallback_count", 0) < max_retries
            else END
        ),
        {
            "fallback": "fallback",
            END: END,
        },
    )

    workflow.add_conditional_edges(
        "fallback",
        lambda state: state.get("fallback_count", 0) <= max_retries,
        {
            True: "retrieve_context",
            False: END,
        },
    )

    return workflow.compile()
