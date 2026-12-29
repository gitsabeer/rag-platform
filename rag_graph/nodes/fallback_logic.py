import json
import re
from typing import Any, Dict

from llm_gateway.router import LLMGateway
from rag_graph.prompts import PromptRegistry
from rag_graph.state import RAGState
from retrieval.models import ChatMessage, ChatRequest


def fallback_logic_node(
    state: RAGState,
    llm_gateway: LLMGateway,
    prompt_registry: PromptRegistry,
) -> Dict[str, Any]:
    """
    Fallback logic based on self-check results.
    Refines the retrieval query and increments fallback_count to guarantee bounded retries.
    """
    needs_rerun = state.get("needs_rerun", False)
    next_fallback_count = state.get("fallback_count", 0) + 1
    existing_debug = dict(state.get("debug") or {})

    if needs_rerun:
        query = state.get("query", "")
        reasoning = state.get("reasoning", "")
        try:
            system_prompt = prompt_registry.fall_back_system(tenant_id=state.get("tenant_id"))
            template = prompt_registry.fall_back(tenant_id=state.get("tenant_id"))
            user_prompt = template.format(query=query, reasoning=reasoning)

            result = llm_gateway.chat(
                ChatRequest(
                    messages=[
                        ChatMessage(role="system", content=system_prompt),
                        ChatMessage(role="user", content=user_prompt),
                    ],
                    temperature=0.0,
                ),
                use_case="rewrite",
            )

            content = (result.content or "").strip()
            match = re.search(r"\{.*\}", content, re.DOTALL)
            refined = json.loads(match.group() if match else content)
            rewritten = refined.get("rewritten_query") or query

            return {
                "rewritten_query": rewritten,
                "fallback_count": next_fallback_count,
                "debug": {
                    **existing_debug,
                    "fallback_refined_query": rewritten,
                    "fallback_reasoning": refined.get("reasoning", ""),
                },
            }
        except Exception as e:
            return {
                "rewritten_query": query,
                "fallback_count": next_fallback_count,
                "debug": {
                    **existing_debug,
                    "fallback_refined_query": query,
                    "fallback_reasoning": f"Refinement failed: {str(e)}",
                },
            }

    return {
        "rewritten_query": state.get("query", ""),
        "fallback_count": next_fallback_count,
    }
