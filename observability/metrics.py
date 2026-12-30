"""
Thread-safe in-process Prometheus metrics registry (zero mandatory external deps).

Tracks:
  - rag_requests_total{tenant_id, endpoint, status, confidence_gated}
  - rag_request_duration_ms{tenant_id, stage} (Histogram for P50/P95/P99 latency)
  - rag_tokens_total{tenant_id, model, token_type} (prompt | completion per tenant)
  - rag_retrieval_confidence{tenant_id} (Histogram)
  - rag_feedback_total{tenant_id, score} (positive | negative)
"""

from collections import defaultdict
import threading
from typing import Dict, Iterable, List, Tuple

LATENCY_BUCKETS_MS: Tuple[float, ...] = (
    50.0,
    100.0,
    250.0,
    500.0,
    1000.0,
    2500.0,
    5000.0,
    10000.0,
)
CONFIDENCE_BUCKETS: Tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9, 1.0)


def _escape_label(value: str) -> str:
    return (
        str(value)
        .replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
    )


def _format_labels(labels: Dict[str, str]) -> str:
    if not labels:
        return ""
    parts = [f'{k}="{_escape_label(v)}"' for k, v in sorted(labels.items())]
    return "{" + ",".join(parts) + "}"


class _HistogramBucketState:
    def __init__(self, bounds: Tuple[float, ...]):
        self.bounds = bounds
        self.counts: List[int] = [0] * len(bounds)
        self.total_count: int = 0
        self.total_sum: float = 0.0

    def observe(self, value: float) -> None:
        v = float(value)
        self.total_count += 1
        self.total_sum += v
        for idx, bound in enumerate(self.bounds):
            if v <= bound:
                self.counts[idx] += 1


class RAGMetricsRegistry:
    """
    Lightweight thread-safe Prometheus exposition registry for RAG observability.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: Dict[Tuple[str, str, str, str], int] = defaultdict(int)
        self._tokens: Dict[Tuple[str, str, str], int] = defaultdict(int)
        self._feedback: Dict[Tuple[str, str], int] = defaultdict(int)
        self._latencies: Dict[Tuple[str, str], _HistogramBucketState] = {}
        self._confidences: Dict[str, _HistogramBucketState] = {}

    def reset(self) -> None:
        with self._lock:
            self._requests.clear()
            self._tokens.clear()
            self._feedback.clear()
            self._latencies.clear()
            self._confidences.clear()

    def record_request(
        self,
        tenant_id: str,
        endpoint: str,
        status: str = "ok",
        confidence_gated: bool = False,
    ) -> None:
        key = (
            tenant_id or "default",
            endpoint,
            status,
            "true" if confidence_gated else "false",
        )
        with self._lock:
            self._requests[key] += 1

    def observe_latency(self, tenant_id: str, stage: str, duration_ms: float) -> None:
        key = (tenant_id or "default", stage)
        with self._lock:
            hist = self._latencies.get(key)
            if hist is None:
                hist = _HistogramBucketState(LATENCY_BUCKETS_MS)
                self._latencies[key] = hist
            hist.observe(max(0.0, float(duration_ms)))

    def observe_confidence(self, tenant_id: str, confidence: float) -> None:
        key = tenant_id or "default"
        with self._lock:
            hist = self._confidences.get(key)
            if hist is None:
                hist = _HistogramBucketState(CONFIDENCE_BUCKETS)
                self._confidences[key] = hist
            hist.observe(max(0.0, min(1.0, float(confidence))))

    def record_tokens(
        self,
        tenant_id: str,
        model: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        t = tenant_id or "default"
        m = model or "unknown"
        p = max(0, int(prompt_tokens or 0))
        c = max(0, int(completion_tokens or 0))
        if not p and not c:
            return
        with self._lock:
            if p:
                self._tokens[(t, m, "prompt")] += p
            if c:
                self._tokens[(t, m, "completion")] += c

    def record_feedback(self, tenant_id: str, feedback: int) -> None:
        label = "positive" if feedback > 0 else ("negative" if feedback < 0 else "neutral")
        key = (tenant_id or "default", label)
        with self._lock:
            self._feedback[key] += 1

    def render_prometheus(self) -> str:
        lines: List[str] = []
        with self._lock:
            # 1. Requests counter
            lines.append("# HELP rag_requests_total Total RAG API requests processed.")
            lines.append("# TYPE rag_requests_total counter")
            for (tenant, endpoint, status, gated), val in sorted(self._requests.items()):
                lbl = _format_labels(
                    {
                        "tenant_id": tenant,
                        "endpoint": endpoint,
                        "status": status,
                        "confidence_gated": gated,
                    }
                )
                lines.append(f"rag_requests_total{lbl} {val}")

            # 2. Tokens counter
            lines.append("# HELP rag_tokens_total Total LLM tokens consumed per tenant and model.")
            lines.append("# TYPE rag_tokens_total counter")
            for (tenant, model, ttype), val in sorted(self._tokens.items()):
                lbl = _format_labels(
                    {"tenant_id": tenant, "model": model, "token_type": ttype}
                )
                lines.append(f"rag_tokens_total{lbl} {val}")

            # 3. Latency histogram
            lines.append("# HELP rag_request_duration_ms Pipeline stage latency in milliseconds.")
            lines.append("# TYPE rag_request_duration_ms histogram")
            for (tenant, stage), hist in sorted(self._latencies.items()):
                for bound, cnt in zip(hist.bounds, hist.counts):
                    lbl = _format_labels(
                        {"tenant_id": tenant, "stage": stage, "le": f"{bound:g}"}
                    )
                    lines.append(f"rag_request_duration_ms_bucket{lbl} {cnt}")
                inf_lbl = _format_labels({"tenant_id": tenant, "stage": stage, "le": "+Inf"})
                base_lbl = _format_labels({"tenant_id": tenant, "stage": stage})
                lines.append(f"rag_request_duration_ms_bucket{inf_lbl} {hist.total_count}")
                lines.append(f"rag_request_duration_ms_sum{base_lbl} {hist.total_sum:.3f}")
                lines.append(f"rag_request_duration_ms_count{base_lbl} {hist.total_count}")

            # 4. Retrieval confidence histogram
            lines.append("# HELP rag_retrieval_confidence Distribution of retrieval confidence scores.")
            lines.append("# TYPE rag_retrieval_confidence histogram")
            for tenant, hist in sorted(self._confidences.items()):
                for bound, cnt in zip(hist.bounds, hist.counts):
                    lbl = _format_labels({"tenant_id": tenant, "le": f"{bound:g}"})
                    lines.append(f"rag_retrieval_confidence_bucket{lbl} {cnt}")
                inf_lbl = _format_labels({"tenant_id": tenant, "le": "+Inf"})
                base_lbl = _format_labels({"tenant_id": tenant})
                lines.append(f"rag_retrieval_confidence_bucket{inf_lbl} {hist.total_count}")
                lines.append(f"rag_retrieval_confidence_sum{base_lbl} {hist.total_sum:.4f}")
                lines.append(f"rag_retrieval_confidence_count{base_lbl} {hist.total_count}")

            # 5. Feedback counter
            lines.append("# HELP rag_feedback_total User feedback submissions per tenant.")
            lines.append("# TYPE rag_feedback_total counter")
            for (tenant, score), val in sorted(self._feedback.items()):
                lbl = _format_labels({"tenant_id": tenant, "score": score})
                lines.append(f"rag_feedback_total{lbl} {val}")

        return "\n".join(lines) + "\n"


def estimate_tokens(text: str) -> int:
    """Fallback token estimator (~4 chars per token) used when streaming providers omit usage metadata."""
    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


def compute_percentile(values: Iterable[float], percentile: float) -> float:
    """Computes nearest-rank percentile (e.g. 50.0, 95.0) for a sequence of numbers."""
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return round(ordered[0], 3)
    k = (len(ordered) - 1) * (max(0.0, min(100.0, percentile)) / 100.0)
    f = int(k)
    c = min(f + 1, len(ordered) - 1)
    if f == c:
        return round(ordered[f], 3)
    return round(ordered[f] + (ordered[c] - ordered[f]) * (k - f), 3)


metrics_registry = RAGMetricsRegistry()
