from typing import Callable, Dict, Optional
from langgraph.graph import StateGraph, END

from llm_gateway.router import LLMGateway
from rag_graph.nodes import (
    build_prompt_node,
    classify_intent_node,
    fallback_logic_node,
    generate_answer_node,
    retrieve_context_node,
    rewrite_query_node,
    self_check_node,
)
from rag_graph.prompts import PromptRegistry
from rag_graph.state import RAGState
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.models import ChatMessage, ChatRequest


def _summarize_node(
    state: RAGState,
    llm_gateway: LLMGateway,
    retriever: HybridRetriever,
    prompt_registry: PromptRegistry,
) -> dict:
    """Retrieves relevant chunks and produces a concise grounded summary."""
    retrieval_update = retrieve_context_node(state, retriever)
    merged_state = {**state, **retrieval_update}
    chunks = merged_state.get("retrieved_chunks", [])
    if not chunks:
        return {
            **retrieval_update,
            "answer": "Not found in the provided context.",
            "citations": [],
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
):
    """
    Builds the RAG LangGraph workflow with intent routing, retrieval,
    prompt fusion, answer generation, grounding self-check, and bounded retries.
    """
    workflow = StateGraph(RAGState)

    workflow.add_node("classify_intent", lambda state: classify_intent_node(state, llm_gateway, prompt_registry))
    workflow.add_node("rewrite_query", lambda state: rewrite_query_node(state, llm_gateway, prompt_registry))
    workflow.add_node("retrieve_context", lambda state: retrieve_context_node(state, retriever))
    workflow.add_node("build_prompt", lambda state: build_prompt_node(state, prompt_registry))
    workflow.add_node("generate_answer", lambda state: generate_answer_node(state, llm_gateway, prompt_registry))
    workflow.add_node("self_check", lambda state: self_check_node(state, llm_gateway, prompt_registry))
    workflow.add_node("fallback", lambda state: fallback_logic_node(state, llm_gateway, prompt_registry))
    workflow.add_node("summarize", lambda state: _summarize_node(state, llm_gateway, retriever, prompt_registry))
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

    workflow.add_edge("rewrite_query", "retrieve_context")
    workflow.add_edge("summarize", END)
    workflow.add_edge("tool_use", END)
    workflow.add_edge("retrieve_context", "build_prompt")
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
