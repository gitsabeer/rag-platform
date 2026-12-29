"""
Lightweight stage timing and optional OpenTelemetry tracing utilities.
Falls back cleanly to in-process timing when opentelemetry-api is not installed.
"""

from contextlib import contextmanager
import time
from typing import Any, Dict, Iterator, Optional

try:
    from opentelemetry import trace as _otel_trace

    _TRACER = _otel_trace.get_tracer("rag-platform")
except ImportError:
    _TRACER = None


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
