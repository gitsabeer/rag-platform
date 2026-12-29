"""
Build offline evaluation datasets (JSONL) from persisted production telemetry logs
(supports both SQLiteMetricsStore and PostgresMetricsStore).
"""

import argparse
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field

from config.settings import global_config
from evaluation.metrics_store import (
    PostgresMetricsStore,
    QueryableMetricsStore,
    SQLiteMetricsStore,
)
from shared.security import redact_pii


class EvalSample(BaseModel):
    request_id: str
    tenant_id: Optional[str] = None
    question: str
    answer: str
    contexts: List[str] = Field(default_factory=list)
    user_feedback: Optional[int] = None
    feedback_notes: Optional[str] = None


def build_eval_dataset(
    store: QueryableMetricsStore,
    output_path: str | Path,
    tenant_id: Optional[str] = None,
    only_with_feedback: bool = False,
    limit: int = 500,
    redact: bool = True,
) -> List[EvalSample]:
    entries = store.list_entries(
        limit=limit,
        tenant_id=tenant_id,
        only_with_feedback=only_with_feedback,
    )

    samples: List[EvalSample] = []
    for entry in entries:
        if not entry.query or not entry.final_answer:
            continue
        contexts = []
        for chunk in entry.retrieved_chunks:
            text = chunk.get("text") or chunk.get("page_content") or ""
            if text:
                contexts.append(redact_pii(text) if redact else text)

        sample = EvalSample(
            request_id=entry.request_id,
            tenant_id=entry.tenant_id,
            question=redact_pii(entry.query) if redact else entry.query,
            answer=redact_pii(entry.final_answer) if redact else entry.final_answer,
            contexts=contexts,
            user_feedback=entry.user_feedback,
            feedback_notes=(
                redact_pii(entry.feedback_notes)
                if (redact and entry.feedback_notes)
                else entry.feedback_notes
            ),
        )
        samples.append(sample)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(s.model_dump_json() + "\n")

    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Export RAG telemetry to JSONL eval dataset.")
    parser.add_argument(
        "--backend",
        default=global_config.metrics_store_backend,
        choices=["sqlite", "postgres"],
        help="Metrics store backend to export from.",
    )
    parser.add_argument("--db_path", default=global_config.metrics_db_path, help="SQLite metrics DB path.")
    parser.add_argument("--database_url", default=global_config.database_url, help="PostgreSQL connection URL.")
    parser.add_argument("--output", default="logs/eval_dataset.jsonl", help="Output JSONL path.")
    parser.add_argument("--tenant_id", default=None, help="Filter by tenant_id.")
    parser.add_argument("--only_with_feedback", action="store_true", help="Only export rated entries.")
    parser.add_argument("--limit", type=int, default=500, help="Max entries to export.")
    args = parser.parse_args()

    if args.backend == "postgres":
        store: QueryableMetricsStore = PostgresMetricsStore(database_url=args.database_url)
    else:
        store = SQLiteMetricsStore(db_path=args.db_path)

    try:
        samples = build_eval_dataset(
            store=store,
            output_path=args.output,
            tenant_id=args.tenant_id,
            only_with_feedback=args.only_with_feedback,
            limit=args.limit,
        )
        print(f"Exported {len(samples)} evaluation samples to {args.output}")
    finally:
        if hasattr(store, "close"):
            store.close()


if __name__ == "__main__":
    main()
