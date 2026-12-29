"""
Security utilities: PII redaction for telemetry/logs and constant-time secret verification.
"""

import hmac
import re
from typing import Any

_PII_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # API keys / Bearer tokens
    (re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE), "Bearer [REDACTED_TOKEN]"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"), "[REDACTED_API_KEY]"),
    # Email addresses
    (re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    # US SSN
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    # Credit card numbers (13-19 digits with optional spaces/hyphens)
    (re.compile(r"\b(?:\d[ -]*?){13,19}\b"), "[REDACTED_CARD]"),
    # Phone numbers (US/international common formats)
    (
        re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}\b"),
        "[REDACTED_PHONE]",
    ),
]


def redact_pii(text: str) -> str:
    """Redact common PII and credential tokens from free-form text."""
    if not text:
        return text
    redacted = text
    for pattern, replacement in _PII_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


def redact_structure(data: Any) -> Any:
    """Recursively redact PII from strings inside dicts/lists for safe telemetry logging."""
    if isinstance(data, str):
        return redact_pii(data)
    if isinstance(data, dict):
        return {k: redact_structure(v) for k, v in data.items()}
    if isinstance(data, list):
        return [redact_structure(item) for item in data]
    return data


def constant_time_equals(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))
