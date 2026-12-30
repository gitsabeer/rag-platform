from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
import time
import uuid
from fastapi import FastAPI, BackgroundTasks, Depends
from fastapi.concurrency import iterate_in_threadpool, run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes_feedback import feedback_router, get_metrics_store
from app.api.routes_ingest import ingest_router
from app.api.routes_observability import observability_router
from app.api.routes_rag import (
    get_conversation_store,
    get_llm_gateway,
    get_prompt_registry,
    get_rag_graph,
    get_retriever,
    rag_router,
)
from app.core.auth import get_auth_context
from app.core.errors import (
    GuardrailViolationError,
    ServiceUnavailableError,
    register_exception_handlers,
)
from app.core.rate_limit import enforce_rate_limit
from config.settings import global_config
from evaluation.metrics_store import MetricsStore
from guardrails.checks import sanitize_output, validate_input
from llm_gateway.router import LLMGateway
from observability.metrics import estimate_tokens, metrics_registry
from observability.tracing import configure_otel, shutdown_otel, trace_stage
from rag_graph.graph_builder import DEFAULT_ABSTENTION_MESSAGE, should_gate_confidence
from rag_graph.nodes import (
    build_prompt_node,
    classify_intent_node,
    multi_step_retrieve_node,
    retrieve_context_node,
    rewrite_query_node,
    select_strategy_node,
)
from rag_graph.prompts import PromptRegistry
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.models import ChatMessage, ChatRequest
from schemas.api import APIChatRequest, APIChatResponse, AuthContext
from shared.logger_util import get_logger
from shared.memory import ConversationMemoryStore
from shared.security import redact_pii, redact_structure
from shared.telemetry import RAGTelemetryHandler

logging.basicConfig(level=logging.INFO)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("RAG Platform API starting up...")
    if global_config.otel_enabled:
        configure_otel(
            service_name=global_config.otel_service_name,
            otlp_endpoint=global_config.otel_exporter_otlp_endpoint,
            fastapi_app=_app,
        )
    yield
    logger.info("RAG Platform API shutting down...")
    if global_config.otel_enabled:
        shutdown_otel()
    try:
        if get_metrics_store.cache_info().currsize > 0:
            store = get_metrics_store()
            if hasattr(store, "close"):
                store.close()
    except Exception as exc:
        logger.warning(f"Error closing metrics store on shutdown: {exc}")


app = FastAPI(title="RAG Platform API", lifespan=lifespan)

# CORS middleware (automatically disables credentials if wildcard "*" origin is configured)
_allow_creds = global_config.cors_allow_credentials and "*" not in global_config.cors_allowed_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=global_config.cors_allowed_origins,
    allow_credentials=_allow_creds,
    allow_methods=global_config.cors_allowed_methods,
    allow_headers=global_config.cors_allowed_headers,
)

register_exception_handlers(app)
app.include_router(rag_router)
app.include_router(feedback_router)
app.include_router(ingest_router)
app.include_router(observability_router)

STATIC_DIR = Path(__file__).resolve().parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def web_chat_ui():
    """Serve the built-in Web Chat & Document Upload UI."""
    return FileResponse(STATIC_DIR / "index.html")


def _resolve_identity(request: APIChatRequest, auth: AuthContext) -> tuple[str, str, list[str]]:
    if auth.auth_method == "jwt":
        return auth.tenant_id, auth.user_id, auth.groups
    return (
        request.tenant_id or auth.tenant_id,
        request.user_id or auth.user_id,
        request.user_groups or auth.groups,
    )


def _extract_sources(citations: list) -> list[str]:
    return list(
        dict.fromkeys(
            c.get("source")
            for c in citations
            if isinstance(c, dict) and c.get("source")
        )
    )


def _sse_event(event_name: str, data: dict) -> str:
    return f"event: {event_name}\ndata: {json.dumps(data, default=str)}\n\n"


@app.get("/health")
async def health_check():
    return {"status": "ok"}


@app.get("/ready")
async def readiness_check():
    """
    Readiness probe verifying the RAG graph and metrics store dependencies are ready.
    """
    try:
        graph_provider = app.dependency_overrides.get(get_rag_graph, get_rag_graph)
        await run_in_threadpool(graph_provider)

        store_provider = app.dependency_overrides.get(get_metrics_store, get_metrics_store)
        store = await run_in_threadpool(store_provider)
        if hasattr(store, "health_check"):
            healthy = await run_in_threadpool(store.health_check)
            if not healthy:
                raise RuntimeError("MetricsStore health check returned False.")

        return {"status": "ready"}
    except Exception as exc:
        logger.warning(f"Readiness check failed: {exc}")
        raise ServiceUnavailableError("RAG platform dependencies are not ready.")


@app.delete("/sessions/{session_id}")
async def clear_session_endpoint(
    session_id: str,
    auth: AuthContext = Depends(get_auth_context),
    _rate_limit=Depends(enforce_rate_limit),
    memory: ConversationMemoryStore = Depends(get_conversation_store),
):
    """Clears multi-turn conversation history for the authenticated tenant + session_id."""
    await run_in_threadpool(memory.clear, auth.tenant_id, session_id)
    return {"status": "cleared", "session_id": session_id, "tenant_id": auth.tenant_id}


@app.post("/chat", response_model=APIChatResponse)
async def chat_endpoint(
    request: APIChatRequest,
    background_tasks: BackgroundTasks,
    auth: AuthContext = Depends(get_auth_context),
    _rate_limit=Depends(enforce_rate_limit),
    graph=Depends(get_rag_graph),
    store: MetricsStore = Depends(get_metrics_store),
    memory: ConversationMemoryStore = Depends(get_conversation_store),
):
    query = request.query
    if global_config.enable_guardrails:
        check = validate_input(query, max_length=global_config.max_query_length)
        if not check.allowed:
            raise GuardrailViolationError(check.reason or "Query rejected by guardrails.")
        query = check.sanitized_text

    tenant_id, user_id, user_groups = _resolve_identity(request, auth)
    session_id = request.session_id or str(uuid.uuid4())

    prior_turns = await run_in_threadpool(memory.get_history, tenant_id, session_id)
    chat_history = [t.model_dump() for t in prior_turns]

    handler = RAGTelemetryHandler(tenant_id=tenant_id, user_id=user_id)

    initial_state = {
        "query": query,
        "session_id": session_id,
        "chat_history": chat_history,
        "tenant_id": tenant_id,
        "user_id": user_id,
        "user_groups": user_groups,
        "filters": request.filters or {},
        "top_k": request.top_k or global_config.default_top_k,
    }

    with trace_stage("total_request", {"tenant_id": tenant_id}) as total_timer:
        final_state = await run_in_threadpool(
            graph.invoke,
            initial_state,
            {"callbacks": [handler]},
        )

    handler.record_stage("total_request", total_timer.duration_ms)
    metrics_registry.observe_latency(tenant_id, "total_request", total_timer.duration_ms)

    debug_info = final_state.get("debug") or {}
    for stage_name, duration_ms in (debug_info.get("stage_latencies") or {}).items():
        handler.record_stage(stage_name, duration_ms)
        metrics_registry.observe_latency(tenant_id, stage_name, duration_ms)
    for model_rec in debug_info.get("models_used") or []:
        if isinstance(model_rec, dict) and model_rec.get("model_name"):
            p_tok = int(model_rec.get("prompt_tokens") or 0)
            c_tok = int(model_rec.get("completion_tokens") or 0)
            t_tok = int(model_rec.get("total_tokens") or (p_tok + c_tok))
            handler.record_model(
                model_rec.get("stage", "generation"),
                model_rec["model_name"],
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=t_tok,
            )
            metrics_registry.record_tokens(
                tenant_id=tenant_id,
                model=model_rec["model_name"],
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
            )

    answer = final_state.get("answer", "I could not generate an answer.")
    if global_config.enable_guardrails:
        answer = sanitize_output(answer)

    confidence = float(final_state.get("retrieval_confidence", 0.0))
    metrics_registry.observe_confidence(tenant_id, confidence)
    metrics_registry.record_request(
        tenant_id=tenant_id,
        endpoint="/chat",
        status="ok",
        confidence_gated=bool(final_state.get("confidence_gated", False)),
    )
    citations = final_state.get("citations", [])
    sources = _extract_sources(citations)

    chunks_for_log = (
        handler.log_entry.retrieved_chunks or final_state.get("retrieved_chunks") or []
    )
    if global_config.enable_pii_redaction:
        handler.log_entry.query = redact_pii(query)
        handler.log_entry.final_answer = redact_pii(answer)
        handler.log_entry.retrieved_chunks = redact_structure(chunks_for_log)
    else:
        handler.log_entry.query = query
        handler.log_entry.final_answer = answer
        handler.log_entry.retrieved_chunks = chunks_for_log

    background_tasks.add_task(memory.append_turn, tenant_id, session_id, query, answer)
    background_tasks.add_task(store.log_request, handler.log_entry)

    return APIChatResponse(
        request_id=handler.log_entry.request_id,
        session_id=session_id,
        answer=answer,
        confidence=confidence,
        sources=sources,
        citations=citations,
        debug=debug_info if request.debug else {},
    )


@app.post("/chat/stream")
async def chat_stream_endpoint(
    request: APIChatRequest,
    auth: AuthContext = Depends(get_auth_context),
    _rate_limit=Depends(enforce_rate_limit),
    llm_gateway: LLMGateway = Depends(get_llm_gateway),
    retriever: HybridRetriever = Depends(get_retriever),
    prompt_registry: PromptRegistry = Depends(get_prompt_registry),
    store: MetricsStore = Depends(get_metrics_store),
    memory: ConversationMemoryStore = Depends(get_conversation_store),
):
    """
    Server-Sent Events (SSE) streaming RAG endpoint.
    Emits:
      - `event: metadata` (request_id, session_id, intent, confidence, sources, citations)
      - `event: token`    ({"token": "..."} streamed token-by-token)
      - `event: done`     (final sanitized answer, citations, confidence, session_id)
    """
    query = request.query
    if global_config.enable_guardrails:
        check = validate_input(query, max_length=global_config.max_query_length)
        if not check.allowed:
            raise GuardrailViolationError(check.reason or "Query rejected by guardrails.")
        query = check.sanitized_text

    tenant_id, user_id, user_groups = _resolve_identity(request, auth)
    session_id = request.session_id or str(uuid.uuid4())
    handler = RAGTelemetryHandler(tenant_id=tenant_id, user_id=user_id)

    prior_turns = await run_in_threadpool(memory.get_history, tenant_id, session_id)
    chat_history = [t.model_dump() for t in prior_turns]

    async def event_generator():
        t_start = time.perf_counter()
        state: dict = {
            "query": query,
            "session_id": session_id,
            "chat_history": chat_history,
            "tenant_id": tenant_id,
            "user_id": user_id,
            "user_groups": user_groups,
            "filters": request.filters or {},
            "top_k": request.top_k or global_config.default_top_k,
        }

        # 1. Intent classification + history-aware rewrite + hybrid retrieval + prompt fusion
        intent_update = await run_in_threadpool(
            classify_intent_node, state, llm_gateway, prompt_registry
        )
        state.update(intent_update)

        rewrite_update = await run_in_threadpool(
            rewrite_query_node, state, llm_gateway, prompt_registry
        )
        state.update(rewrite_update)

        strategy_update = select_strategy_node(state)
        state.update(strategy_update)

        if state.get("search_strategy") == "multi_hop":
            retrieval_update = await run_in_threadpool(
                multi_step_retrieve_node, state, llm_gateway, retriever
            )
        else:
            retrieval_update = await run_in_threadpool(retrieve_context_node, state, retriever)
        state.update(retrieval_update)

        confidence = float(state.get("retrieval_confidence", 0.0))

        # Confidence gate: abstain cleanly without calling the LLM when retrieval confidence is below threshold
        if should_gate_confidence(state):
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
            debug_info = dict(state.get("debug") or {})
            debug_info["confidence_gate"] = {
                "triggered": True,
                "confidence": confidence,
                "threshold": global_config.min_retrieval_confidence,
                "action": "abstain",
            }
            yield _sse_event(
                "metadata",
                {
                    "request_id": handler.log_entry.request_id,
                    "session_id": session_id,
                    "intent": state.get("intent", "qa"),
                    "rewritten_query": state.get("rewritten_query", query),
                    "confidence": confidence,
                    "confidence_gated": True,
                    "sources": [],
                    "citations": [],
                },
            )
            yield _sse_event("token", {"token": DEFAULT_ABSTENTION_MESSAGE})

            for stage_name, duration_ms in (debug_info.get("stage_latencies") or {}).items():
                handler.record_stage(stage_name, duration_ms)
                metrics_registry.observe_latency(tenant_id, stage_name, duration_ms)
            handler.record_stage("total_request", total_ms)
            metrics_registry.observe_latency(tenant_id, "total_request", total_ms)
            metrics_registry.observe_confidence(tenant_id, confidence)
            metrics_registry.record_request(
                tenant_id=tenant_id,
                endpoint="/chat/stream",
                status="ok",
                confidence_gated=True,
            )

            chunks_for_log = state.get("retrieved_chunks") or []
            if global_config.enable_pii_redaction:
                handler.log_entry.query = redact_pii(query)
                handler.log_entry.final_answer = redact_pii(DEFAULT_ABSTENTION_MESSAGE)
                handler.log_entry.retrieved_chunks = redact_structure(chunks_for_log)
            else:
                handler.log_entry.query = query
                handler.log_entry.final_answer = DEFAULT_ABSTENTION_MESSAGE
                handler.log_entry.retrieved_chunks = chunks_for_log

            await run_in_threadpool(
                memory.append_turn, tenant_id, session_id, query, DEFAULT_ABSTENTION_MESSAGE
            )
            await run_in_threadpool(store.log_request, handler.log_entry)

            yield _sse_event(
                "done",
                {
                    "request_id": handler.log_entry.request_id,
                    "session_id": session_id,
                    "answer": DEFAULT_ABSTENTION_MESSAGE,
                    "confidence": confidence,
                    "confidence_gated": True,
                    "sources": [],
                    "citations": [],
                    "debug": debug_info if request.debug else {},
                },
            )
            return

        prompt_update = await run_in_threadpool(build_prompt_node, state, prompt_registry)
        state.update(prompt_update)

        citations = state.get("citations", [])
        sources = _extract_sources(citations)

        yield _sse_event(
            "metadata",
            {
                "request_id": handler.log_entry.request_id,
                "session_id": session_id,
                "intent": state.get("intent", "qa"),
                "rewritten_query": state.get("rewritten_query", query),
                "search_strategy": state.get("search_strategy", "hybrid"),
                "confidence": confidence,
                "sources": sources,
                "citations": citations,
            },
        )

        # 2. Stream generation tokens live via LLMGateway.stream_chat
        system_prompt = prompt_registry.rag_core(tenant_id=tenant_id)
        chat_req = ChatRequest(
            messages=[
                ChatMessage(role="system", content=system_prompt),
                ChatMessage(role="user", content=state.get("prompt", query)),
            ]
        )

        gen_start = time.perf_counter()
        collected_tokens: list[str] = []
        try:
            token_iter = llm_gateway.stream_chat(chat_req, use_case="rag_answer")
            async for token in iterate_in_threadpool(token_iter):
                collected_tokens.append(token)
                yield _sse_event("token", {"token": token})
        except Exception as exc:
            logger.error(f"Streaming generation failed: {exc}", exc_info=True)
            yield _sse_event("error", {"error": "stream_error", "detail": str(exc)})
            return

        gen_ms = round((time.perf_counter() - gen_start) * 1000.0, 3)
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 3)

        answer = "".join(collected_tokens) or "I could not generate an answer."
        if global_config.enable_guardrails:
            answer = sanitize_output(answer)

        # 3. Record latencies, token estimates, persist multi-turn memory & PII-safe telemetry
        debug_info = state.get("debug") or {}
        for stage_name, duration_ms in (debug_info.get("stage_latencies") or {}).items():
            handler.record_stage(stage_name, duration_ms)
            metrics_registry.observe_latency(tenant_id, stage_name, duration_ms)
        handler.record_stage("llm_generation", gen_ms)
        handler.record_stage("total_request", total_ms)
        metrics_registry.observe_latency(tenant_id, "llm_generation", gen_ms)
        metrics_registry.observe_latency(tenant_id, "total_request", total_ms)
        metrics_registry.observe_confidence(tenant_id, confidence)
        metrics_registry.record_request(
            tenant_id=tenant_id,
            endpoint="/chat/stream",
            status="ok",
            confidence_gated=False,
        )

        prompt_tok_est = estimate_tokens(system_prompt) + estimate_tokens(state.get("prompt", query))
        comp_tok_est = estimate_tokens(answer)
        raw_gemini_model = getattr(getattr(llm_gateway, "gemini_client", None), "chat_model_default", None)
        if global_config.default_chat_provider == "gemini":
            stream_model = (
                raw_gemini_model
                if isinstance(raw_gemini_model, str) and raw_gemini_model
                else global_config.gemini_chat_model
            )
        elif global_config.default_chat_provider == "openai":
            stream_model = global_config.openai_chat_model
        else:
            stream_model = global_config.local_chat_model
        stream_model = str(stream_model or global_config.default_chat_provider)
        handler.record_model(
            "generation",
            stream_model,
            prompt_tokens=prompt_tok_est,
            completion_tokens=comp_tok_est,
            total_tokens=prompt_tok_est + comp_tok_est,
        )
        metrics_registry.record_tokens(
            tenant_id=tenant_id,
            model=stream_model,
            prompt_tokens=prompt_tok_est,
            completion_tokens=comp_tok_est,
        )

        chunks_for_log = state.get("retrieved_chunks") or []
        if global_config.enable_pii_redaction:
            handler.log_entry.query = redact_pii(query)
            handler.log_entry.final_answer = redact_pii(answer)
            handler.log_entry.retrieved_chunks = redact_structure(chunks_for_log)
        else:
            handler.log_entry.query = query
            handler.log_entry.final_answer = answer
            handler.log_entry.retrieved_chunks = chunks_for_log

        await run_in_threadpool(memory.append_turn, tenant_id, session_id, query, answer)
        await run_in_threadpool(store.log_request, handler.log_entry)

        yield _sse_event(
            "done",
            {
                "request_id": handler.log_entry.request_id,
                "session_id": session_id,
                "answer": answer,
                "confidence": confidence,
                "sources": sources,
                "citations": citations,
                "debug": debug_info if request.debug else {},
            },
        )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
