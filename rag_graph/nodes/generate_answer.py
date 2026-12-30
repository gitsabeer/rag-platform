from typing import Dict, Any

from llm_gateway.router import LLMGateway
from observability.tracing import trace_stage
from rag_graph.prompts import PromptRegistry
from rag_graph.state import RAGState
from retrieval.models import ChatMessage, ChatRequest


def generate_answer_node(
    state: RAGState,
    llm_gateway: LLMGateway,
    prompt_registry: PromptRegistry,
) -> Dict[str, Any]:
    """
    Generates the final answer using the LLM gateway and records generation telemetry.
    """
    prompt = state.get("prompt", "")
    system_prompt = prompt_registry.rag_core(tenant_id=state.get("tenant_id"))
    existing_debug = dict(state.get("debug") or {})
    stage_latencies = dict(existing_debug.get("stage_latencies") or {})
    models_used = list(existing_debug.get("models_used") or [])

    try:
        with trace_stage("llm_generation", {"tenant_id": state.get("tenant_id")}) as timer:
            result = llm_gateway.chat(
                ChatRequest(
                    messages=[
                        ChatMessage(role="system", content=system_prompt),
                        ChatMessage(role="user", content=prompt),
                    ]
                ),
                use_case="rag_answer",
            )

        stage_latencies["llm_generation"] = timer.duration_ms
        model_name = getattr(result, "model", None) or (
            result.get("model") if isinstance(result, dict) else None
        )
        usage = getattr(result, "usage", None)
        p_tok = int(getattr(usage, "prompt_tokens", 0) or 0) if usage is not None else 0
        c_tok = int(getattr(usage, "completion_tokens", 0) or 0) if usage is not None else 0
        t_tok = int(getattr(usage, "total_tokens", 0) or (p_tok + c_tok)) if usage is not None else 0
        if model_name:
            models_used.append(
                {
                    "stage": "generation",
                    "model_name": model_name,
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "total_tokens": t_tok,
                }
            )

        if hasattr(result, "content"):
            answer = result.content
        elif isinstance(result, dict):
            answer = result.get("content", "")
        else:
            answer = ""

        return {
            "answer": answer,
            "raw_completion": result,
            "debug": {
                **existing_debug,
                "stage_latencies": stage_latencies,
                "models_used": models_used,
            },
        }
    except Exception:
        return {"answer": "Error generating answer", "raw_completion": None}
