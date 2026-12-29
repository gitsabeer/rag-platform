"""
Structured API exceptions and FastAPI exception handlers.
"""

from typing import Dict, Optional
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from shared.logger_util import get_logger

logger = get_logger(__name__)


class RAGPlatformError(Exception):
    status_code: int = 500
    error_code: str = "internal_error"

    def __init__(self, detail: str, headers: Optional[Dict[str, str]] = None):
        super().__init__(detail)
        self.detail = detail
        self.headers = headers or {}


class AuthenticationError(RAGPlatformError):
    status_code = 401
    error_code = "unauthorized"


class GuardrailViolationError(RAGPlatformError):
    status_code = 400
    error_code = "guardrail_violation"


class RateLimitExceededError(RAGPlatformError):
    status_code = 429
    error_code = "rate_limit_exceeded"

    def __init__(self, detail: str, retry_after: int = 60):
        super().__init__(detail, headers={"Retry-After": str(max(1, retry_after))})


class ServiceUnavailableError(RAGPlatformError):
    status_code = 503
    error_code = "service_unavailable"


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(RAGPlatformError)
    async def handle_platform_error(_request: Request, exc: RAGPlatformError):
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.error_code, "detail": exc.detail},
            headers=exc.headers or None,
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, exc: Exception):
        logger.error(f"Unhandled API error: {exc}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"error": "internal_error", "detail": "An unexpected error occurred."},
        )
