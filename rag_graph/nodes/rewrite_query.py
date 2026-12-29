from typing import Any

from llm_gateway.router import LLMGateway
from rag_graph.prompts import PromptRegistry
from rag_graph.state import RAGState
from retrieval.models import ChatMessage, ChatRequest
from shared.logger_util import get_logger
from shared.memory import format_history

logger = get_logger(__name__)


def rewrite_query_node(
    state: RAGState,
    llm_gateway: LLMGateway,
    prompt_registry: PromptRegistry,
) -> dict[str, Any]:
    """
    Rewrite the user query to improve retrieval quality.
    When multi-turn `chat_history` is present, resolves coreferences/follow-ups
    into a standalone search query.
    """
    query = (state.get("query") or "").strip()
    chat_history = state.get("chat_history") or []

    # Standalone first-turn queries do not need LLM rewriting; rewriting often replaces
    # domain acronyms (e.g. SLA, PTO, TTL) or adds speculative words that degrade
    # cross-encoder reranker confidence and adds an unnecessary LLM roundtrip.
    if not chat_history:
        return {"rewritten_query": query}

    template = prompt_registry.query_rewrite(tenant_id=state.get("tenant_id"))
    prompt_content = template.replace("{query}", query)

    history_block = format_history(chat_history)
    prompt_content = (
        f"Recent Conversation History:\n{history_block}\n\n"
        "Resolve any pronouns or follow-up references using the conversation history above.\n\n"
        f"{prompt_content}"
    )

    try:
        result = llm_gateway.chat(
            ChatRequest(messages=[ChatMessage(role="user", content=prompt_content)]),
            use_case="rewrite",
        )
        rewritten_query = (result.content or "").strip()
        if not rewritten_query:
            rewritten_query = query
    except Exception as e:
        logger.warning(f"Error in rewrite_query_node: {e}")
        rewritten_query = query

    return {"rewritten_query": rewritten_query}
