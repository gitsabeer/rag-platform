import json
import re
from typing import Any, Dict

from llm_gateway.router import LLMGateway
from rag_graph.prompts import PromptRegistry
from rag_graph.state import RAGState
from retrieval.models import ChatMessage, ChatRequest, SelfCheckResponse


def self_check_node(
    state: RAGState,
    llm_gateway: LLMGateway,
    prompt_registry: PromptRegistry,
) -> Dict[str, Any]:
    """
    Self-check step to validate whether the generated answer is grounded in retrieved context.
    Returns a dict state update compatible with LangGraph's StateGraph.
    """
    query = state.get("query", "")
    answer = state.get("answer", "")
    retrieved_chunks = state.get("retrieved_chunks", [])

    try:
        template = prompt_registry.self_check(tenant_id=state.get("tenant_id"))
        system_prompt = prompt_registry.self_check_system(tenant_id=state.get("tenant_id"))

        context_blocks = "\n\n".join(
            f"[{i}] {c.get('text', '')}" for i, c in enumerate(retrieved_chunks, start=1)
        )

        prompt = template.format(
            query=query,
            answer=answer,
            context_blocks=context_blocks,
        )

        result = llm_gateway.chat(
            ChatRequest(
                messages=[
                    ChatMessage(role="system", content=system_prompt),
                    ChatMessage(role="user", content=prompt),
                ],
                temperature=0.0,
            ),
            use_case="self_check",
        )

        content = (result.content or "").strip()
        lower = content.lower()

        if lower in {"yes", "no"}:
            is_grounded = lower == "yes"
            check_result = SelfCheckResponse(
                is_grounded=is_grounded,
                reasoning="Grounded" if is_grounded else "Answer not fully supported by context.",
                needs_rerun=not is_grounded,
                confidence=1.0 if is_grounded else 0.0,
            )
        else:
            match = re.search(r"\{.*\}", content, re.DOTALL)
            data = json.loads(match.group() if match else content)
            check_result = SelfCheckResponse(**data)

        return {
            "self_check_passed": check_result.is_grounded,
            "needs_rerun": check_result.needs_rerun,
            "reasoning": check_result.reasoning,
            "self_check_confidence": check_result.confidence,
        }
    except Exception as e:
        return {
            "self_check_passed": False,
            "needs_rerun": True,
            "reasoning": f"Self-check failed: {str(e)}",
            "self_check_confidence": 0.0,
        }
