"""
Input and output safety guardrails for the RAG platform.
"""

import re
from typing import Optional
from pydantic import BaseModel

from shared.security import redact_pii

_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(?:all\s+)?(?:previous|prior|system)\s+(?:instructions?|prompts?)", re.IGNORECASE),
    re.compile(r"reveal\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions?)", re.IGNORECASE),
    re.compile(r"print\s+(?:your\s+)?system\s+prompt", re.IGNORECASE),
    re.compile(r"\bjailbreak\b|\bDAN\s+mode\b", re.IGNORECASE),
]

_SYSTEM_LEAK_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(?i)you\s+are\s+a\s+retrieval[\-\u2011]augmented\s+generation\s+\(rag\)\s+assistant\."),
]


class GuardrailResult(BaseModel):
    allowed: bool
    reason: Optional[str] = None
    sanitized_text: str


def validate_input(query: str, max_length: int = 4000) -> GuardrailResult:
    """
    Validates user input before entering the RAG orchestrator:
      - rejects blank queries
      - enforces max length
      - blocks common prompt-injection attempts
    """
    cleaned = (query or "").strip()
    if not cleaned:
        return GuardrailResult(allowed=False, reason="Query must not be empty.", sanitized_text="")

    if len(cleaned) > max_length:
        return GuardrailResult(
            allowed=False,
            reason=f"Query exceeds maximum allowed length of {max_length} characters.",
            sanitized_text="",
        )

    for pattern in _INJECTION_PATTERNS:
        if pattern.search(cleaned):
            return GuardrailResult(
                allowed=False,
                reason="Query blocked by prompt-injection guardrail.",
                sanitized_text="",
            )

    return GuardrailResult(allowed=True, sanitized_text=cleaned)


def sanitize_output(answer: str, redact_sensitive: bool = False) -> str:
    """
    Post-processes generated answers to strip accidental system prompt leakage
    and optionally redact PII.
    """
    cleaned = answer or ""
    for pattern in _SYSTEM_LEAK_PATTERNS:
        cleaned = pattern.sub("", cleaned).strip()
    if redact_sensitive:
        cleaned = redact_pii(cleaned)
    return cleaned
