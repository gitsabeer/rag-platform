# `guardrails` — Safety, Policy & PII Guardrails

The `guardrails` module provides pre-retrieval input validation and post-generation output sanitization enforced in `app/main.py` and `app/api/routes_rag.py`.

---

## Files

| File | Description |
| :--- | :--- |
| `checks.py` | Implements `GuardrailResult`, `validate_input(query, max_length)` (blank/length checks and prompt-injection pattern detection), and `sanitize_output(answer, redact_sensitive)` (system-prompt leak stripping and optional PII redaction). |
| `__init__.py` | Re-exports `GuardrailResult`, `validate_input`, and `sanitize_output`. |

---

## Configuration

Controlled via `GlobalConfig` (`config/settings.py`):
- `ENABLE_GUARDRAILS` (default: `True`)
- `MAX_QUERY_LENGTH` (default: `4000`)
- `ENABLE_PII_REDACTION` (default: `True`)
