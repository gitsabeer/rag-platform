"""
Observability & Audit Trail router:
  - GET /metrics       -> Prometheus text exposition format (latency histograms, tokens, confidence, feedback)
  - GET /audit/logs    -> PII-safe retrieval access audit trail ("who saw which chunks when")
  - GET /audit/usage   -> Aggregated per-tenant token accounting & P50/P95 latency summary
"""

from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import PlainTextResponse

from app.api.routes_feedback import get_metrics_store
from app.core.auth import get_auth_context
from app.core.errors import GuardrailViolationError, ServiceUnavailableError
from app.core.rate_limit import enforce_rate_limit
from config.settings import global_config
from evaluation.metrics_store import MetricsStore
from observability.metrics import compute_percentile, metrics_registry
from schemas.api import (
    AccessedChunkAudit,
    AuditLogEntry,
    AuditLogResponse,
    AuthContext,
    TenantUsageSummary,
)
from shared.telemetry import RAGLogEntry

observability_router = APIRouter(tags=["observability"])


def _resolve_tenant(tenant_id: Optional[str], auth: AuthContext) -> str:
    if auth.auth_method == "jwt":
        return auth.tenant_id
    return tenant_id or auth.tenant_id


def _extract_accessed_chunks(entry: RAGLogEntry) -> List[AccessedChunkAudit]:
    accessed: List[AccessedChunkAudit] = []
    for raw in entry.retrieved_chunks or []:
        if not isinstance(raw, dict):
            continue
        meta = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
        doc_id = str(raw.get("doc_id") or meta.get("doc_id") or "")
        chunk_id = str(raw.get("chunk_id") or meta.get("chunk_id") or "")
        source = str(meta.get("source") or raw.get("source") or "")
        page_val = meta.get("page")
        page = int(page_val) if isinstance(page_val, int) else None
        score_val = raw.get("score")
        score = round(float(score_val), 4) if isinstance(score_val, (int, float)) else None
        accessed.append(
            AccessedChunkAudit(
                doc_id=doc_id,
                chunk_id=chunk_id,
                source=source,
                page=page,
                score=score,
            )
        )
    return accessed


def _extract_total_latency(entry: RAGLogEntry) -> Optional[float]:
    for stage in entry.latencies or []:
        if stage.stage_name == "total_request":
            return round(float(stage.duration_ms), 3)
    if entry.latencies:
        return round(sum(float(s.duration_ms) for s in entry.latencies), 3)
    return None


@observability_router.get("/metrics", response_class=PlainTextResponse)
async def prometheus_metrics():
    """Exports live Prometheus metrics in standard text exposition format."""
    if not global_config.enable_prometheus_metrics:
        raise ServiceUnavailableError("Prometheus metrics endpoint is disabled.")
    return PlainTextResponse(
        content=metrics_registry.render_prometheus(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@observability_router.get("/audit/logs", response_model=AuditLogResponse)
async def get_audit_logs(
    tenant_id: Optional[str] = Query(default=None),
    user_id: Optional[str] = Query(default=None),
    doc_id: Optional[str] = Query(default=None),
    since: Optional[str] = Query(
        default=None,
        description="Optional ISO-8601 timestamp lower bound (e.g. 2026-12-01T00:00:00Z).",
    ),
    limit: int = Query(default=100, ge=1, le=1000),
    auth: AuthContext = Depends(get_auth_context),
    _rate_limit=Depends(enforce_rate_limit),
    store: MetricsStore = Depends(get_metrics_store),
):
    """
    Returns PII-safe audit trail of who accessed which document chunks and when,
    strictly isolated to the authenticated tenant.
    """
    if not hasattr(store, "list_entries"):
        raise ServiceUnavailableError("Active MetricsStore does not support audit queries.")

    since_dt: Optional[datetime] = None
    if since:
        try:
            parsed = datetime.fromisoformat(since.replace("Z", "+00:00"))
            since_dt = parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        except ValueError as exc:
            raise GuardrailViolationError(f"Invalid ISO-8601 'since' timestamp: {since}") from exc

    resolved_tenant = _resolve_tenant(tenant_id, auth)
    fetch_limit = min(limit * 4, 2000) if (user_id or doc_id or since_dt) else limit
    raw_entries: List[RAGLogEntry] = await run_in_threadpool(
        store.list_entries,
        fetch_limit,
        resolved_tenant,
        False,
    )

    audit_entries: List[AuditLogEntry] = []
    for entry in raw_entries:
        if user_id and (entry.user_id or "") != user_id:
            continue
        entry_ts = (
            entry.timestamp
            if entry.timestamp.tzinfo
            else entry.timestamp.replace(tzinfo=timezone.utc)
        )
        if since_dt and entry_ts < since_dt:
            continue

        accessed = _extract_accessed_chunks(entry)
        if doc_id and not any(c.doc_id == doc_id for c in accessed):
            continue

        audit_entries.append(
            AuditLogEntry(
                request_id=entry.request_id,
                timestamp=entry_ts.isoformat(),
                tenant_id=entry.tenant_id or resolved_tenant,
                user_id=entry.user_id or "anonymous",
                query=entry.query,
                accessed_chunks=accessed,
                models_used=list(dict.fromkeys(m.model_name for m in entry.models_used if m.model_name)),
                prompt_tokens=entry.total_prompt_tokens,
                completion_tokens=entry.total_completion_tokens,
                total_tokens=entry.total_tokens,
                total_latency_ms=_extract_total_latency(entry),
                user_feedback=entry.user_feedback,
            )
        )
        if len(audit_entries) >= limit:
            break

    return AuditLogResponse(
        tenant_id=resolved_tenant,
        total_entries=len(audit_entries),
        entries=audit_entries,
    )


@observability_router.get("/audit/usage", response_model=TenantUsageSummary)
async def get_tenant_usage_summary(
    tenant_id: Optional[str] = Query(default=None),
    limit: int = Query(default=500, ge=1, le=5000),
    auth: AuthContext = Depends(get_auth_context),
    _rate_limit=Depends(enforce_rate_limit),
    store: MetricsStore = Depends(get_metrics_store),
):
    """
    Aggregates per-tenant token consumption, model breakdown, P50/P95 stage latencies,
    and user feedback counts from the durable MetricsStore.
    """
    if not hasattr(store, "list_entries"):
        raise ServiceUnavailableError("Active MetricsStore does not support usage queries.")

    resolved_tenant = _resolve_tenant(tenant_id, auth)
    entries: List[RAGLogEntry] = await run_in_threadpool(
        store.list_entries,
        limit,
        resolved_tenant,
        False,
    )

    prompt_total = 0
    completion_total = 0
    tokens_total = 0
    tokens_by_model: Dict[str, int] = defaultdict(int)
    latencies_by_stage: Dict[str, List[float]] = defaultdict(list)
    pos_fb = 0
    neg_fb = 0

    for entry in entries:
        prompt_total += entry.total_prompt_tokens
        completion_total += entry.total_completion_tokens
        tokens_total += entry.total_tokens
        for m in entry.models_used:
            tok = m.total_tokens or (m.prompt_tokens + m.completion_tokens)
            if m.model_name and tok:
                tokens_by_model[m.model_name] += tok
        for lat in entry.latencies:
            latencies_by_stage[lat.stage_name].append(float(lat.duration_ms))
        if entry.user_feedback is not None:
            if entry.user_feedback > 0:
                pos_fb += 1
            elif entry.user_feedback < 0:
                neg_fb += 1

    p50 = {stage: compute_percentile(vals, 50.0) for stage, vals in sorted(latencies_by_stage.items())}
    p95 = {stage: compute_percentile(vals, 95.0) for stage, vals in sorted(latencies_by_stage.items())}

    return TenantUsageSummary(
        tenant_id=resolved_tenant,
        total_requests=len(entries),
        prompt_tokens=prompt_total,
        completion_tokens=completion_total,
        total_tokens=tokens_total,
        tokens_by_model=dict(tokens_by_model),
        p50_latency_ms=p50,
        p95_latency_ms=p95,
        positive_feedback=pos_fb,
        negative_feedback=neg_fb,
    )
