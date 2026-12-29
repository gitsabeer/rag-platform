"""
Authentication and multi-tenant context extraction for FastAPI routes.
"""

from typing import Optional
from fastapi import Header

from app.core.errors import AuthenticationError
from config.settings import global_config
from schemas.api import AuthContext
from shared.security import constant_time_equals


def get_auth_context(
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None),
    x_tenant_id: Optional[str] = Header(default=None),
    x_user_id: Optional[str] = Header(default=None),
    x_user_groups: Optional[str] = Header(default=None),
) -> AuthContext:
    """
    Validates API credentials when `global_config.require_auth` is enabled,
    and extracts multi-tenant identity from request headers.
    """
    if global_config.require_auth:
        if not global_config.api_key:
            raise AuthenticationError("Server authentication is misconfigured.")

        provided_key = x_api_key
        if not provided_key and authorization and authorization.lower().startswith("bearer "):
            provided_key = authorization.split(" ", 1)[1].strip()

        if not provided_key or not constant_time_equals(provided_key, global_config.api_key):
            raise AuthenticationError("Invalid or missing API credentials.")

        if not x_tenant_id:
            raise AuthenticationError("Missing required X-Tenant-Id header.")

    groups = (
        [g.strip() for g in x_user_groups.split(",") if g.strip()]
        if x_user_groups
        else list(global_config.default_user_groups)
    )
    return AuthContext(
        user_id=x_user_id or "anonymous",
        tenant_id=x_tenant_id or global_config.default_tenant_id,
        groups=groups,
    )
