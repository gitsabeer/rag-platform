"""
Security tests for JWT / OIDC Authentication (`app/core/auth.py` & FastAPI routes):
- Real RS256 asymmetric signature verification (PEM & mocked JWKS client)
- Expired token, wrong issuer, wrong audience, tampered signature rejection
- Algorithm-confusion rejection (symmetric secret blocked when RS256 configured)
- Namespaced (Auth0-style) and dot-nested tenant/group claim extraction
- Anti-spoofing: spoofed X-Tenant-Id headers & JSON body tenant_id/user_id/groups
  cannot override verified JWT claims on /chat or /rag/query
"""

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
import jwt
import pytest

from app.api.routes_feedback import get_metrics_store
from app.api.routes_rag import get_rag_graph
from app.core.auth import JWTVerifier
from app.core.errors import AuthenticationError
from app.main import app
from config.settings import global_config


def _generate_rsa_keypair() -> tuple[str, str]:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    priv_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("ascii")
    pub_pem = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("ascii")
    return priv_pem, pub_pem


def _sign_rs256(private_pem: str, payload: dict) -> str:
    return jwt.encode(payload, private_pem, algorithm="RS256")


def test_jwt_verifier_rs256_claims_and_jwks():
    priv_pem, pub_pem = _generate_rsa_keypair()
    now = datetime.now(timezone.utc)
    token = _sign_rs256(
        priv_pem,
        {
            "sub": "user_123",
            "https://acme.example.com/tenant_id": "tenant_acme",
            "org": {"groups": ["engineering", "security"]},
            "iss": "https://auth.acme.example.com/",
            "aud": "rag-platform-api",
            "exp": now + timedelta(minutes=15),
        },
    )

    # 1. Static PEM verification with namespaced tenant + dotted groups claim
    verifier = JWTVerifier(
        public_key=pub_pem,
        algorithms=["RS256"],
        issuer="https://auth.acme.example.com/",
        audience="rag-platform-api",
        tenant_claim="https://acme.example.com/tenant_id",
        groups_claim="org.groups",
    )
    ctx = verifier.verify_token(token)
    assert ctx.user_id == "user_123"
    assert ctx.tenant_id == "tenant_acme"
    assert ctx.groups == ["engineering", "security"]
    assert ctx.auth_method == "jwt"

    # 2. JWKS client path
    fake_jwk_client = MagicMock()
    fake_jwk_client.get_signing_key_from_jwt.return_value = MagicMock(key=pub_pem)
    jwks_verifier = JWTVerifier(
        jwk_client=fake_jwk_client,
        algorithms=["RS256"],
        issuer="https://auth.acme.example.com/",
        audience="rag-platform-api",
        tenant_claim="https://acme.example.com/tenant_id",
        groups_claim="org.groups",
    )
    ctx2 = jwks_verifier.verify_token(token)
    assert ctx2.tenant_id == "tenant_acme"
    fake_jwk_client.get_signing_key_from_jwt.assert_called_once_with(token)


def test_jwt_verifier_rejects_expired_tampered_bad_iss_aud_and_alg_confusion():
    priv_pem, pub_pem = _generate_rsa_keypair()
    other_priv_pem, _ = _generate_rsa_keypair()
    now = datetime.now(timezone.utc)

    verifier = JWTVerifier(
        public_key=pub_pem,
        algorithms=["RS256"],
        issuer="https://issuer.good/",
        audience="rag-api",
    )

    # Expired token
    expired = _sign_rs256(
        priv_pem,
        {"sub": "u1", "tenant_id": "t1", "iss": "https://issuer.good/", "aud": "rag-api", "exp": now - timedelta(minutes=5)},
    )
    with pytest.raises(AuthenticationError, match="expired"):
        verifier.verify_token(expired)

    # Wrong signature key
    tampered = _sign_rs256(
        other_priv_pem,
        {"sub": "u1", "tenant_id": "t1", "iss": "https://issuer.good/", "aud": "rag-api", "exp": now + timedelta(minutes=5)},
    )
    with pytest.raises(AuthenticationError):
        verifier.verify_token(tampered)

    # Wrong issuer
    bad_iss = _sign_rs256(
        priv_pem,
        {"sub": "u1", "tenant_id": "t1", "iss": "https://issuer.evil/", "aud": "rag-api", "exp": now + timedelta(minutes=5)},
    )
    with pytest.raises(AuthenticationError, match="issuer"):
        verifier.verify_token(bad_iss)

    # Wrong audience
    bad_aud = _sign_rs256(
        priv_pem,
        {"sub": "u1", "tenant_id": "t1", "iss": "https://issuer.good/", "aud": "wrong-api", "exp": now + timedelta(minutes=5)},
    )
    with pytest.raises(AuthenticationError, match="audience"):
        verifier.verify_token(bad_aud)

    # Missing required tenant claim
    no_tenant = _sign_rs256(
        priv_pem,
        {"sub": "u1", "iss": "https://issuer.good/", "aud": "rag-api", "exp": now + timedelta(minutes=5)},
    )
    with pytest.raises(AuthenticationError, match="tenant"):
        verifier.verify_token(no_tenant)

    # Algorithm confusion guard: symmetric secret disallowed with RS256 algorithms
    confused_verifier = JWTVerifier(secret_key="shared-secret", algorithms=["RS256"])
    hs_token = jwt.encode(
        {"sub": "u1", "tenant_id": "t1", "exp": now + timedelta(minutes=5)},
        "shared-secret",
        algorithm="HS256",
    )
    with pytest.raises(AuthenticationError, match="Symmetric"):
        confused_verifier.verify_token(hs_token)


def test_fastapi_jwt_mode_blocks_unauthenticated_and_prevents_tenant_spoofing():
    priv_pem, pub_pem = _generate_rsa_keypair()
    now = datetime.now(timezone.utc)
    valid_token = _sign_rs256(
        priv_pem,
        {
            "sub": "verified_user",
            "tenant_id": "verified_tenant",
            "groups": ["staff"],
            "iss": "https://idp.example.com/",
            "aud": "rag-platform",
            "exp": now + timedelta(minutes=10),
        },
    )

    captured_states: list[dict] = []
    fake_graph = MagicMock()

    def fake_invoke(state, config=None):
        captured_states.append(dict(state))
        return {
            "answer": "Verified answer.",
            "retrieval_confidence": 0.9,
            "citations": [],
            "retrieved_chunks": [],
        }

    fake_graph.invoke.side_effect = fake_invoke
    mock_store = MagicMock()

    app.dependency_overrides[get_rag_graph] = lambda: fake_graph
    app.dependency_overrides[get_metrics_store] = lambda: mock_store

    try:
        with (
            patch.object(global_config, "auth_mode", "jwt"),
            patch.object(global_config, "jwt_public_key", pub_pem),
            patch.object(global_config, "jwt_jwks_url", ""),
            patch.object(global_config, "jwt_algorithms", ["RS256"]),
            patch.object(global_config, "jwt_issuer", "https://idp.example.com/"),
            patch.object(global_config, "jwt_audience", "rag-platform"),
        ):
            with TestClient(app) as client:
                # 1. Missing Bearer token -> 401
                r_no_auth = client.post("/chat", json={"query": "hello"})
                assert r_no_auth.status_code == 401
                assert r_no_auth.json()["error"] == "unauthorized"

                # 2. Valid JWT + attempted spoofing via BOTH headers AND JSON body
                r_spoof = client.post(
                    "/chat",
                    json={
                        "query": "What is our roadmap?",
                        "tenant_id": "evil_tenant",
                        "user_id": "evil_admin",
                        "user_groups": ["superadmin"],
                    },
                    headers={
                        "Authorization": f"Bearer {valid_token}",
                        "X-Tenant-Id": "evil_header_tenant",
                        "X-User-Id": "evil_header_user",
                        "X-User-Groups": "superadmin",
                    },
                )
                assert r_spoof.status_code == 200
                assert captured_states[-1]["tenant_id"] == "verified_tenant"
                assert captured_states[-1]["user_id"] == "verified_user"
                assert captured_states[-1]["user_groups"] == ["staff"]

                # 3. Same anti-spoofing enforcement on /rag/query
                r_rag = client.post(
                    "/rag/query",
                    json={
                        "query": "What is our roadmap?",
                        "tenant_id": "evil_tenant",
                    },
                    headers={"Authorization": f"Bearer {valid_token}"},
                )
                assert r_rag.status_code == 200
                assert captured_states[-1]["tenant_id"] == "verified_tenant"
                assert captured_states[-1]["user_id"] == "verified_user"
    finally:
        app.dependency_overrides.clear()
