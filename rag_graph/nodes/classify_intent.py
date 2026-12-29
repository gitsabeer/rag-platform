import json
import re
from typing import Any

from llm_gateway.router import LLMGateway
from rag_graph.prompts import PromptRegistry
from rag_graph.state import RAGState
from retrieval.models import ChatMessage, ChatRequest

VALID_INTENTS = {"qa", "search", "summarize", "tool"}


def classify_intent_node(
    state: RAGState,
    llm_gateway: LLMGateway,
    prompt_registry: PromptRegistry,
) -> dict[str, Any]:
    """
    Classify user intent to determine routing strategy.

    input :
        query: str
    output :
        intent: qa|search|summarize|tool
    """
    query = state.get("query", "")
    system = prompt_registry.intent_classifier(tenant_id=state.get("tenant_id"))
    system = system.replace("{query}", query)

    try:
        result = llm_gateway.chat(
            ChatRequest(
                messages=[
                    ChatMessage(role="system", content=system),
                    ChatMessage(role="user", content=query),
                ]
            ),
            use_case="intent_classification",
        )

        content = (result.content or "").strip()
        match = re.search(r"\{.*\}", content, re.DOTALL)
        intent_data = json.loads(match.group() if match else content)

        raw_intent = str(intent_data.get("intent", "qa")).lower().strip()
        intent = raw_intent if raw_intent in VALID_INTENTS else "qa"
        reasoning = str(intent_data.get("reasoning", ""))
        confidence = float(intent_data.get("confidence", 0.0))
    except Exception:
        intent = "qa"
        reasoning = ""
        confidence = 0.0

    return {
        "intent": intent,
        "intent_reasoning": reasoning,
        "intent_confidence": confidence,
    }
