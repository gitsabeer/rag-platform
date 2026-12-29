from functools import lru_cache
from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool

from app.core.auth import get_auth_context
from app.core.errors import GuardrailViolationError
from app.core.rate_limit import enforce_rate_limit
from config.settings import global_config
from guardrails.checks import sanitize_output, validate_input
from llm_gateway.gemini_client import GeminiClient
from llm_gateway.local_client import LocalClient
from llm_gateway.openai_client import OpenAIClient
from llm_gateway.router import LLMGateway
from rag_graph.graph_builder import build_rag_graph
from rag_graph.prompts import PromptRegistry, load_prompts
from retrieval.hybrid_retriever import HybridRetriever
from schemas.api import APIChatRequest, AuthContext
from shared.memory import ConversationMemoryStore, build_conversation_store

rag_router = APIRouter()


@lru_cache(maxsize=1)
def get_llm_gateway() -> LLMGateway:
    openai_client = (
        OpenAIClient(
            api_key=global_config.openai_api_key,
            chat_model_default=global_config.openai_chat_model,
            embedding_model_default=global_config.openai_embedding_model,
            vision_model_default=global_config.openai_vision_model,
        )
        if global_config.openai_api_key
        else None
    )
    gemini_client = (
        GeminiClient(
            api_key=global_config.gemini_api_key,
            chat_model_default=global_config.gemini_chat_model,
            vision_model_default=global_config.gemini_vision_model,
        )
        if global_config.gemini_api_key
        else None
    )
    local_client = LocalClient(
        chat_model_default=global_config.local_chat_model,
        embedding_model_default=global_config.local_embedding_model,
        vision_model_default=global_config.local_vision_model,
    )
    return LLMGateway(
        openai_client=openai_client,
        gemini_client=gemini_client,
        local_client=local_client,
    )


@lru_cache(maxsize=1)
def get_retriever() -> HybridRetriever:
    return HybridRetriever(get_llm_gateway())


@lru_cache(maxsize=1)
def get_prompt_registry() -> PromptRegistry:
    return load_prompts()


@lru_cache(maxsize=1)
def get_conversation_store() -> ConversationMemoryStore:
    return build_conversation_store()


@lru_cache(maxsize=1)
def get_rag_graph():
    return build_rag_graph(
        llm_gateway=get_llm_gateway(),
        retriever=get_retriever(),
        prompt_registry=get_prompt_registry(),
        max_retries=global_config.max_retries,
    )


@rag_router.post("/rag/query")
async def rag_query(
    request: APIChatRequest,
    auth: AuthContext = Depends(get_auth_context),
    _rate_limit=Depends(enforce_rate_limit),
    graph=Depends(get_rag_graph),
    memory: ConversationMemoryStore = Depends(get_conversation_store),
):
    query = request.query
    if global_config.enable_guardrails:
        check = validate_input(query, max_length=global_config.max_query_length)
        if not check.allowed:
            raise GuardrailViolationError(check.reason or "Query rejected by guardrails.")
        query = check.sanitized_text

    if auth.auth_method == "jwt":
        user_id = auth.user_id
        tenant_id = auth.tenant_id
        user_groups = auth.groups
    else:
        user_id = request.user_id or auth.user_id
        tenant_id = request.tenant_id or auth.tenant_id
        user_groups = request.user_groups or auth.groups

    chat_history = []
    if request.session_id:
        turns = await run_in_threadpool(memory.get_history, tenant_id, request.session_id)
        chat_history = [t.model_dump() for t in turns]

    initial_state = {
        "query": query,
        "session_id": request.session_id,
        "chat_history": chat_history,
        "user_id": user_id,
        "tenant_id": tenant_id,
        "user_groups": user_groups,
        "filters": request.filters or {},
        "top_k": request.top_k or global_config.default_top_k,
    }
    result = await run_in_threadpool(graph.invoke, initial_state)
    if isinstance(result, dict):
        if "answer" in result and global_config.enable_guardrails:
            result["answer"] = sanitize_output(result["answer"])
        if request.session_id and result.get("answer"):
            await run_in_threadpool(
                memory.append_turn, tenant_id, request.session_id, query, result["answer"]
            )
        if not request.debug:
            result = {k: v for k, v in result.items() if k not in {"debug", "raw_completion"}}
    return result
