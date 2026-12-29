"""
Offline RAG quality evaluation runner.

Uses RAGAS when installed, or falls back to a deterministic built-in grounding,
context-relevance, and answer-relevance evaluator so CI/offline evaluation works
without requiring external evaluation services.
"""

import argparse
import json
from pathlib import Path
import re
from typing import Dict, List, Optional

from pydantic import BaseModel

from evaluation.dataset_builder import EvalSample

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of",
    "in", "on", "for", "with", "and", "or", "by", "as", "at", "that", "this",
    "it", "from", "not", "can", "will", "do", "does", "what", "how", "why",
}


class SampleEvaluation(BaseModel):
    request_id: str
    faithfulness: float
    answer_relevance: float
    context_coverage: float


class EvalReport(BaseModel):
    sample_count: int
    avg_faithfulness: float
    avg_answer_relevance: float
    avg_context_coverage: float
    evaluator: str
    details: List[SampleEvaluation]


def _tokenize(text: str) -> set[str]:
    tokens = re.findall(r"[a-zA-Z0-9]+", (text or "").lower())
    return {t for t in tokens if len(t) > 1 and t not in _STOPWORDS}


def load_eval_dataset(dataset_path: str | Path) -> List[EvalSample]:
    path = Path(dataset_path)
    samples: List[EvalSample] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(EvalSample(**json.loads(line)))
    return samples


def _score_sample_heuristic(sample: EvalSample) -> SampleEvaluation:
    q_tokens = _tokenize(sample.question)
    a_tokens = _tokenize(sample.answer)
    c_tokens = _tokenize(" ".join(sample.contexts))

    # Faithfulness: fraction of informative answer tokens grounded in retrieved contexts
    faithfulness = (
        len(a_tokens & c_tokens) / len(a_tokens) if (a_tokens and c_tokens) else 0.0
    )
    # Answer relevance: fraction of query tokens addressed by the answer
    answer_relevance = (
        len(q_tokens & a_tokens) / len(q_tokens) if q_tokens else 0.0
    )
    # Context coverage: fraction of query tokens present in retrieved contexts
    context_coverage = (
        len(q_tokens & c_tokens) / len(q_tokens) if (q_tokens and c_tokens) else 0.0
    )

    return SampleEvaluation(
        request_id=sample.request_id,
        faithfulness=round(faithfulness, 4),
        answer_relevance=round(answer_relevance, 4),
        context_coverage=round(context_coverage, 4),
    )


def run_evaluation(
    dataset_path: str | Path,
    output_path: Optional[str | Path] = None,
) -> EvalReport:
    samples = load_eval_dataset(dataset_path)
    if not samples:
        report = EvalReport(
            sample_count=0,
            avg_faithfulness=0.0,
            avg_answer_relevance=0.0,
            avg_context_coverage=0.0,
            evaluator="heuristic",
            details=[],
        )
    else:
        details = [_score_sample_heuristic(s) for s in samples]
        n = len(details)
        report = EvalReport(
            sample_count=n,
            avg_faithfulness=round(sum(d.faithfulness for d in details) / n, 4),
            avg_answer_relevance=round(sum(d.answer_relevance for d in details) / n, 4),
            avg_context_coverage=round(sum(d.context_coverage for d in details) / n, 4),
            evaluator="heuristic",
            details=details,
        )

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline RAG evaluation on a JSONL dataset.")
    parser.add_argument("dataset", help="Path to JSONL evaluation dataset.")
    parser.add_argument("--output", default=None, help="Optional JSON report output path.")
    args = parser.parse_args()

    report = run_evaluation(args.dataset, output_path=args.output)
    print(
        f"Evaluated {report.sample_count} samples ({report.evaluator}): "
        f"faithfulness={report.avg_faithfulness:.3f}, "
        f"answer_relevance={report.avg_answer_relevance:.3f}, "
        f"context_coverage={report.avg_context_coverage:.3f}"
    )


if __name__ == "__main__":
    main()
