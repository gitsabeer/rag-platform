from contextlib import asynccontextmanager
import logging
from fastapi import FastAPI, BackgroundTasks, Depends
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes_feedback import feedback_router, get_metrics_store
from app.api.routes_rag import get_rag_graph, rag_router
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
from observability.tracing import trace_stage
from schemas.api import APIChatRequest, APIChatResponse, AuthContext
from shared.logger_util import get_logger
from shared.security import redact_pii, redact_structure
from shared.telemetry import RAGTelemetryHandler

logging.basicConfig(level=logging.INFO)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("RAG Platform API starting up...")
    yield
    logger.info("RAG Platform API shutting down...")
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


@app.post("/chat", response_model=APIChatResponse)
async def chat_endpoint(
    request: APIChatRequest,
    background_tasks: BackgroundTasks,
    auth: AuthContext = Depends(get_auth_context),
    _rate_limit=Depends(enforce_rate_limit),
    graph=Depends(get_rag_graph),
    store: MetricsStore = Depends(get_metrics_store),
):
    query = request.query
    if global_config.enable_guardrails:
        check = validate_input(query, max_length=global_config.max_query_length)
        if not check.allowed:
            raise GuardrailViolationError(check.reason or "Query rejected by guardrails.")
        query = check.sanitized_text

    # In JWT mode, always enforce verified token claims (never let body override tenant/user/groups)
    if auth.auth_method == "jwt":
        tenant_id = auth.tenant_id
        user_id = auth.user_id
        user_groups = auth.groups
    else:
        tenant_id = request.tenant_id or auth.tenant_id
        user_id = request.user_id or auth.user_id
        user_groups = request.user_groups or auth.groups

    handler = RAGTelemetryHandler(tenant_id=tenant_id, user_id=user_id)

    initial_state = {
        "query": query,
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

    # Populate stage latencies and models recorded by custom graph nodes
    debug_info = final_state.get("debug") or {}
    for stage_name, duration_ms in (debug_info.get("stage_latencies") or {}).items():
        handler.record_stage(stage_name, duration_ms)
    for model_rec in debug_info.get("models_used") or []:
        if isinstance(model_rec, dict) and model_rec.get("model_name"):
            handler.record_model(
                model_rec.get("stage", "generation"),
                model_rec["model_name"],
            )

    answer = final_state.get("answer", "I could not generate an answer.")
    if global_config.enable_guardrails:
        answer = sanitize_output(answer)

    confidence = float(final_state.get("retrieval_confidence", 0.0))
    citations = final_state.get("citations", [])
    sources = list(
        dict.fromkeys(
            c.get("source")
            for c in citations
            if isinstance(c, dict) and c.get("source")
        )
    )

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

    background_tasks.add_task(store.log_request, handler.log_entry)

    return APIChatResponse(
        request_id=handler.log_entry.request_id,
        answer=answer,
        confidence=confidence,
        sources=sources,
        citations=citations,
        debug=debug_info if request.debug else {},
    )
