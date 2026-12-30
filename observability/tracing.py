"""
Lightweight stage timing and optional OpenTelemetry tracing utilities.
Falls back cleanly to in-process timing when opentelemetry-api is not installed.
"""

from contextlib import contextmanager
import logging
import time
from typing import Any, Dict, Iterator, Optional

logger = logging.getLogger(__name__)

try:
    from opentelemetry import trace as _otel_trace

    _TRACER = _otel_trace.get_tracer("rag-platform")
except ImportError:
    _otel_trace = None
    _TRACER = None


def configure_otel(
    service_name: str = "rag-platform",
    otlp_endpoint: str = "",
    fastapi_app: Optional[Any] = None,
) -> bool:
    """
    Bootstraps OpenTelemetry tracing with an optional OTLP HTTP exporter and
    FastAPI auto-instrumentation when OpenTelemetry SDK packages are installed.
    Returns True if configured, False if optional OTel packages are unavailable.
    """
    global _TRACER
    if _otel_trace is None:
        logger.info("opentelemetry-api not installed; skipping OTel bootstrap.")
        return False

    try:
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
    except ImportError:
        logger.info("opentelemetry-sdk not installed; skipping OTel tracer provider setup.")
        return False

    resource = Resource.create({"service.name": service_name})
    provider = TracerProvider(resource=resource)

    if otlp_endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )

            exporter = OTLPSpanExporter(endpoint=otlp_endpoint)
            provider.add_span_processor(BatchSpanProcessor(exporter))
            logger.info(f"Configured OpenTelemetry OTLP exporter -> {otlp_endpoint}")
        except ImportError:
            logger.warning(
                "opentelemetry-exporter-otlp not installed; falling back to ConsoleSpanExporter."
            )
            provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    else:
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))

    _otel_trace.set_tracer_provider(provider)
    _TRACER = _otel_trace.get_tracer(service_name)

    if fastapi_app is not None:
        try:
            from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

            FastAPIInstrumentor.instrument_app(fastapi_app)
            logger.info("Instrumented FastAPI app with OpenTelemetry.")
        except ImportError:
            logger.info("opentelemetry-instrumentation-fastapi not installed; skipping auto-instrumentation.")

    return True


def shutdown_otel() -> None:
    """Flushes and shuts down the active OpenTelemetry TracerProvider if configured."""
    if _otel_trace is None:
        return
    provider = _otel_trace.get_tracer_provider()
    if hasattr(provider, "shutdown"):
        try:
            provider.shutdown()
        except Exception as exc:
            logger.warning(f"Error shutting down OpenTelemetry provider: {exc}")


class StageTimer:
    def __init__(self, name: str):
        self.name = name
        self.duration_ms: float = 0.0
        self._start: float = 0.0

    def __enter__(self) -> "StageTimer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb) -> None:
        self.duration_ms = round((time.perf_counter() - self._start) * 1000.0, 3)


@contextmanager
def trace_stage(
    name: str,
    attributes: Optional[Dict[str, Any]] = None,
) -> Iterator[StageTimer]:
    """
    Measures a pipeline stage's latency in milliseconds and emits an OpenTelemetry
    span when opentelemetry-api is available.
    """
    timer = StageTimer(name)
    if _TRACER is not None:
        with _TRACER.start_as_current_span(name) as span:
            if attributes:
                for k, v in attributes.items():
                    if v is not None:
                        span.set_attribute(k, str(v))
            with timer:
                yield timer
            span.set_attribute("duration_ms", timer.duration_ms)
    else:
        with timer:
            yield timer
