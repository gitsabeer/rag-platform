"""
Authentication and multi-tenant context extraction for FastAPI routes.

Supports three modes via `global_config.auth_mode`:
  - "none": Local development fallback using optional headers / configured defaults.
  - "api_key": Constant-time shared API key + required X-Tenant-Id header.
  - "jwt": Cryptographic JWT / OIDC verification (JWKS URL, static PEM public key,
           or HS256 secret) where tenant_id, user_id, and groups are extracted
           strictly from verified token claims (untrusted headers/body cannot override).
"""

from functools import lru_cache
from typing import Any, List, Optional

from fastapi import Header
import jwt
from jwt import PyJWKClient

from app.core.errors import AuthenticationError
from config.settings import global_config
from schemas.api import AuthContext
from shared.security import constant_time_equals

_SYMMETRIC_ALGS = {"HS256", "HS384", "HS512"}


def _extract_claim(claims: dict[str, Any], claim_path: str) -> Any:
    """
    Looks up a claim by exact key first (supporting namespaced OIDC keys such as
    'https://example.com/tenant_id'), then falls back to dot-separated nesting
    (e.g. 'org.tenant_id').
    """
    if not claim_path:
        return None
    if claim_path in claims:
        return claims[claim_path]

    current: Any = claims
    for part in claim_path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return None
    return current


def _normalize_groups(raw_groups: Any) -> List[str]:
    if raw_groups is None:
        return []
    if isinstance(raw_groups, list):
        return [str(g).strip() for g in raw_groups if str(g).strip()]
    if isinstance(raw_groups, str):
        sep = "," if "," in raw_groups else " "
        return [g.strip() for g in raw_groups.split(sep) if g.strip()]
    return [str(raw_groups).strip()]


class JWTVerifier:
    """
    Verifies OIDC / JWT Bearer tokens using PyJWT + cryptography.
    Supports:
      - JWKS endpoint with automatic caching and key-rotation lookup (`PyJWKClient`)
      - Static PEM public key (asymmetric RS256 / ES256)
      - Shared secret (symmetric HS256/HS384/HS512, only when explicitly configured)
    """

    def __init__(
        self,
        jwks_url: str = "",
        public_key: str = "",
        secret_key: str = "",
        algorithms: Optional[List[str]] = None,
        issuer: str = "",
        audience: str = "",
        jwks_cache_ttl_seconds: int = 300,
        leeway_seconds: int = 10,
        user_claim: str = "sub",
        tenant_claim: str = "tenant_id",
        groups_claim: str = "groups",
        require_tenant_claim: bool = True,
        jwk_client: Optional[Any] = None,
    ):
        allowed = [alg for alg in (algorithms or ["RS256", "ES256"]) if alg.lower() != "none"]
        if not allowed:
            raise ValueError("jwt_algorithms must include at least one valid signing algorithm.")

        self.jwks_url = jwks_url
        self.public_key = public_key
        self.secret_key = secret_key
        self.algorithms = allowed
        self.issuer = issuer
        self.audience = audience
        self.leeway_seconds = leeway_seconds
        self.user_claim = user_claim
        self.tenant_claim = tenant_claim
        self.groups_claim = groups_claim
        self.require_tenant_claim = require_tenant_claim

        if jwk_client is not None:
            self._jwk_client = jwk_client
        elif jwks_url:
            self._jwk_client = PyJWKClient(
                jwks_url,
                cache_jwk_set=True,
                lifespan=jwks_cache_ttl_seconds,
            )
        else:
            self._jwk_client = None

    def _resolve_signing_key(self, token: str) -> Any:
        if self._jwk_client is not None:
            try:
                return self._jwk_client.get_signing_key_from_jwt(token).key
            except Exception as exc:
                raise AuthenticationError(f"Unable to resolve signing key from JWKS: {exc}") from exc

        if self.public_key:
            return self.public_key

        if self.secret_key:
            if not set(self.algorithms).issubset(_SYMMETRIC_ALGS):
                raise AuthenticationError(
                    "Symmetric jwt_secret_key cannot be used with asymmetric jwt_algorithms."
                )
            return self.secret_key

        raise AuthenticationError(
            "JWT authentication is enabled but no JWKS URL, public key, or secret key is configured."
        )

    def verify_token(self, token: str) -> AuthContext:
        if not token or not token.strip():
            raise AuthenticationError("Missing Bearer token.")

        signing_key = self._resolve_signing_key(token)

        options = {
            "require": ["exp"],
            "verify_signature": True,
            "verify_exp": True,
            "verify_aud": bool(self.audience),
            "verify_iss": bool(self.issuer),
        }

        decode_kwargs: dict[str, Any] = {
            "algorithms": self.algorithms,
            "options": options,
            "leeway": self.leeway_seconds,
        }
        if self.audience:
            decode_kwargs["audience"] = self.audience
        if self.issuer:
            decode_kwargs["issuer"] = self.issuer

        try:
            claims = jwt.decode(token, signing_key, **decode_kwargs)
        except jwt.ExpiredSignatureError as exc:
            raise AuthenticationError("Token has expired.") from exc
        except jwt.InvalidAudienceError as exc:
            raise AuthenticationError("Token audience is invalid.") from exc
        except jwt.InvalidIssuerError as exc:
            raise AuthenticationError("Token issuer is invalid.") from exc
        except jwt.PyJWTError as exc:
            raise AuthenticationError(f"Invalid authentication token: {exc}") from exc

        user_id = _extract_claim(claims, self.user_claim)
        if not user_id:
            raise AuthenticationError(f"Token missing required user claim '{self.user_claim}'.")

        tenant_id = _extract_claim(claims, self.tenant_claim)
        if not tenant_id:
            if self.require_tenant_claim:
                raise AuthenticationError(f"Token missing required tenant claim '{self.tenant_claim}'.")
            tenant_id = global_config.default_tenant_id

        groups = _normalize_groups(_extract_claim(claims, self.groups_claim))

        return AuthContext(
            user_id=str(user_id),
            tenant_id=str(tenant_id),
            groups=groups,
            auth_method="jwt",
            claims=claims,
        )


@lru_cache(maxsize=4)
def _get_cached_verifier(
    jwks_url: str,
    public_key: str,
    secret_key: str,
    algorithms_tuple: tuple[str, ...],
    issuer: str,
    audience: str,
    cache_ttl: int,
    leeway: int,
    user_claim: str,
    tenant_claim: str,
    groups_claim: str,
    require_tenant_claim: bool,
) -> JWTVerifier:
    return JWTVerifier(
        jwks_url=jwks_url,
        public_key=public_key,
        secret_key=secret_key,
        algorithms=list(algorithms_tuple),
        issuer=issuer,
        audience=audience,
        jwks_cache_ttl_seconds=cache_ttl,
        leeway_seconds=leeway,
        user_claim=user_claim,
        tenant_claim=tenant_claim,
        groups_claim=groups_claim,
        require_tenant_claim=require_tenant_claim,
    )


def get_jwt_verifier() -> JWTVerifier:
    return _get_cached_verifier(
        jwks_url=global_config.jwt_jwks_url,
        public_key=global_config.jwt_public_key,
        secret_key=global_config.jwt_secret_key,
        algorithms_tuple=tuple(global_config.jwt_algorithms),
        issuer=global_config.jwt_issuer,
        audience=global_config.jwt_audience,
        cache_ttl=global_config.jwt_jwks_cache_ttl_seconds,
        leeway=global_config.jwt_leeway_seconds,
        user_claim=global_config.jwt_user_claim,
        tenant_claim=global_config.jwt_tenant_claim,
        groups_claim=global_config.jwt_groups_claim,
        require_tenant_claim=global_config.jwt_require_tenant_claim,
    )


def _extract_bearer_token(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    parts = authorization.strip().split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip() or None
    return None


def get_auth_context(
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None),
    x_tenant_id: Optional[str] = Header(default=None),
    x_user_id: Optional[str] = Header(default=None),
    x_user_groups: Optional[str] = Header(default=None),
) -> AuthContext:
    """
    FastAPI dependency resolving AuthContext according to `global_config.auth_mode`.
    """
    mode = (global_config.auth_mode or "none").lower().strip()
    if mode == "none" and global_config.require_auth:
        mode = "api_key"

    if mode == "jwt":
        token = _extract_bearer_token(authorization)
        if not token:
            raise AuthenticationError("Missing Authorization: Bearer <token> header.")
        verifier = get_jwt_verifier()
        return verifier.verify_token(token)

    if mode == "api_key":
        if not global_config.api_key:
            raise AuthenticationError("Server authentication is misconfigured.")

        provided_key = x_api_key or _extract_bearer_token(authorization)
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
            tenant_id=x_tenant_id,
            groups=groups,
            auth_method="api_key",
        )

    groups = (
        [g.strip() for g in x_user_groups.split(",") if g.strip()]
        if x_user_groups
        else list(global_config.default_user_groups)
    )
    return AuthContext(
        user_id=x_user_id or "anonymous",
        tenant_id=x_tenant_id or global_config.default_tenant_id,
        groups=groups,
        auth_method="none",
    )
