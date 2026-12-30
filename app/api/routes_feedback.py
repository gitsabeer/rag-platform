from functools import lru_cache
from fastapi import APIRouter, BackgroundTasks, Depends

from app.core.auth import get_auth_context
from app.core.rate_limit import enforce_rate_limit
from config.settings import global_config
from evaluation.metrics_store import MetricsStore, build_metrics_store
from observability.metrics import metrics_registry
from schemas.api import AuthContext, FeedbackRequest
from shared.security import redact_pii

feedback_router = APIRouter()


@lru_cache(maxsize=1)
def get_metrics_store() -> MetricsStore:
    return build_metrics_store()


@feedback_router.post("/feedback")
async def feedback_endpoint(
    request: FeedbackRequest,
    background_tasks: BackgroundTasks,
    auth: AuthContext = Depends(get_auth_context),
    _rate_limit=Depends(enforce_rate_limit),
    store: MetricsStore = Depends(get_metrics_store),
):
    notes = (
        redact_pii(request.notes)
        if (request.notes and global_config.enable_pii_redaction)
        else request.notes
    )
    metrics_registry.record_feedback(auth.tenant_id, request.feedback)
    background_tasks.add_task(
        store.update_feedback,
        request_id=request.request_id,
        feedback=request.feedback,
        notes=notes,
    )
    return {"status": "success", "message": "Feedback received"}
