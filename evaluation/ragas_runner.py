"""
Offline & CI/CD RAG quality evaluation runner.

Supports three evaluation modes:
  - "heuristic" (default): deterministic, zero-cost lexical scoring for fast offline CI
  - "llm_judge": structured JSON LLM-as-a-judge evaluation via the platform's LLMGateway
                 (measures faithfulness, answer_relevance, context_coverage,
                 retrieval_precision, and hallucination_rate with rationale)
  - "ragas":     uses the `ragas` library when installed, falling back cleanly to
                 `llm_judge` (if an LLMGateway is provided) or `heuristic`

Also supports CI/CD regression gates (`--min_faithfulness`, `--max_hallucination_rate`).
"""

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any, List, Literal, Optional

from pydantic import BaseModel, Field

from evaluation.dataset_builder import EvalSample
from retrieval.models import ChatMessage, ChatRequest
from shared.logger_util import get_logger

logger = get_logger(__name__)

EvalMode = Literal["heuristic", "llm_judge", "ragas"]

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of",
    "in", "on", "for", "with", "and", "or", "by", "as", "at", "that", "this",
    "it", "from", "not", "can", "will", "do", "does", "what", "how", "why",
}

_LLM_JUDGE_SYSTEM = (
    "You are an impartial RAG quality evaluator. Score the assistant's answer strictly "
    "against the user question and retrieved contexts. Return ONLY valid JSON with keys: "
    "faithfulness (0.0-1.0), answer_relevance (0.0-1.0), context_coverage (0.0-1.0), "
    "retrieval_precision (0.0-1.0), hallucination_rate (0.0-1.0), reasoning (short string)."
)


class SampleEvaluation(BaseModel):
    request_id: str
    faithfulness: float
    answer_relevance: float
    context_coverage: float
    retrieval_precision: float = 0.0
    hallucination_rate: float = 0.0
    reasoning: str = ""


class EvalReport(BaseModel):
    sample_count: int
    avg_faithfulness: float
    avg_answer_relevance: float
    avg_context_coverage: float
    avg_retrieval_precision: float = 0.0
    avg_hallucination_rate: float = 0.0
    evaluator: str
    passed_gate: bool = True
    gate_failures: List[str] = Field(default_factory=list)
    details: List[SampleEvaluation]


def _clamp01(value: Any, default: float = 0.0) -> float:
    try:
        return round(max(0.0, min(1.0, float(value))), 4)
    except (TypeError, ValueError):
        return round(default, 4)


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
        len(q_tokens & c_tokens) / len(q_tokens) if q_tokens else 0.0
    )
    # Retrieval precision: fraction of retrieved chunks sharing salient terms with query/answer
    target_tokens = q_tokens | a_tokens
    if sample.contexts and target_tokens:
        relevant_chunks = sum(
            1 for ctx in sample.contexts if (_tokenize(ctx) & target_tokens)
        )
        retrieval_precision = relevant_chunks / len(sample.contexts)
    else:
        retrieval_precision = 0.0

    hallucination_rate = max(0.0, 1.0 - faithfulness)

    return SampleEvaluation(
        request_id=sample.request_id,
        faithfulness=round(faithfulness, 4),
        answer_relevance=round(answer_relevance, 4),
        context_coverage=round(context_coverage, 4),
        retrieval_precision=round(retrieval_precision, 4),
        hallucination_rate=round(hallucination_rate, 4),
    )


def _score_sample_llm_judge(sample: EvalSample, llm_gateway: Any) -> SampleEvaluation:
    """Evaluates a sample using LLM-as-a-judge via LLMGateway, falling back to heuristic on parse error."""
    contexts_text = "\n\n".join(
        f"[Context {idx + 1}]\n{ctx}" for idx, ctx in enumerate(sample.contexts)
    ) or "(no contexts retrieved)"

    user_prompt = (
        f"Question:\n{sample.question}\n\n"
        f"Retrieved Contexts:\n{contexts_text}\n\n"
        f"Answer:\n{sample.answer}\n\n"
        "Return ONLY the JSON evaluation object."
    )

    try:
        resp = llm_gateway.chat(
            ChatRequest(
                messages=[
                    ChatMessage(role="system", content=_LLM_JUDGE_SYSTEM),
                    ChatMessage(role="user", content=user_prompt),
                ],
                temperature=0.0,
            ),
            use_case="evaluation",
        )
        raw_content = (getattr(resp, "content", "") or "").strip()
        match = re.search(r"\{.*\}", raw_content, re.DOTALL)
        parsed = json.loads(match.group() if match else raw_content)

        faithfulness = _clamp01(parsed.get("faithfulness"), 0.0)
        answer_relevance = _clamp01(parsed.get("answer_relevance"), 0.0)
        context_coverage = _clamp01(parsed.get("context_coverage"), 0.0)
        retrieval_precision = _clamp01(
            parsed.get("retrieval_precision"), context_coverage
        )
        hallucination_rate = _clamp01(
            parsed.get("hallucination_rate"), max(0.0, 1.0 - faithfulness)
        )
        reasoning = str(parsed.get("reasoning") or "").strip()

        return SampleEvaluation(
            request_id=sample.request_id,
            faithfulness=faithfulness,
            answer_relevance=answer_relevance,
            context_coverage=context_coverage,
            retrieval_precision=retrieval_precision,
            hallucination_rate=hallucination_rate,
            reasoning=reasoning,
        )
    except Exception as exc:
        logger.warning(
            f"LLM judge evaluation failed for request_id='{sample.request_id}' ({exc}); falling back to heuristic."
        )
        fallback = _score_sample_heuristic(sample)
        fallback.reasoning = f"heuristic_fallback: {exc}"
        return fallback


def _run_ragas_library(samples: List[EvalSample]) -> Optional[List[SampleEvaluation]]:
    """Attempts evaluation with the optional `ragas` library; returns None if unavailable."""
    try:
        from datasets import Dataset
        from ragas import evaluate as ragas_evaluate
        from ragas.metrics import answer_relevancy, context_precision, faithfulness
    except ImportError:
        return None

    ds = Dataset.from_dict(
        {
            "question": [s.question for s in samples],
            "answer": [s.answer for s in samples],
            "contexts": [s.contexts for s in samples],
        }
    )
    result = ragas_evaluate(ds, metrics=[faithfulness, answer_relevancy, context_precision])
    df = result.to_pandas()

    details: List[SampleEvaluation] = []
    for sample, (_, row) in zip(samples, df.iterrows()):
        f_score = _clamp01(row.get("faithfulness"), 0.0)
        ar_score = _clamp01(row.get("answer_relevancy"), 0.0)
        cp_score = _clamp01(row.get("context_precision"), 0.0)
        details.append(
            SampleEvaluation(
                request_id=sample.request_id,
                faithfulness=f_score,
                answer_relevance=ar_score,
                context_coverage=cp_score,
                retrieval_precision=cp_score,
                hallucination_rate=round(max(0.0, 1.0 - f_score), 4),
            )
        )
    return details


def _apply_quality_gates(
    report: EvalReport,
    min_faithfulness: Optional[float] = None,
    max_hallucination_rate: Optional[float] = None,
    min_answer_relevance: Optional[float] = None,
) -> EvalReport:
    failures: List[str] = []
    if min_faithfulness is not None and report.avg_faithfulness < min_faithfulness:
        failures.append(
            f"avg_faithfulness {report.avg_faithfulness:.4f} < min_faithfulness {min_faithfulness:.4f}"
        )
    if max_hallucination_rate is not None and report.avg_hallucination_rate > max_hallucination_rate:
        failures.append(
            f"avg_hallucination_rate {report.avg_hallucination_rate:.4f} > max_hallucination_rate {max_hallucination_rate:.4f}"
        )
    if min_answer_relevance is not None and report.avg_answer_relevance < min_answer_relevance:
        failures.append(
            f"avg_answer_relevance {report.avg_answer_relevance:.4f} < min_answer_relevance {min_answer_relevance:.4f}"
        )
    report.passed_gate = len(failures) == 0
    report.gate_failures = failures
    return report


def run_evaluation(
    dataset_path: str | Path,
    output_path: Optional[str | Path] = None,
    mode: EvalMode = "heuristic",
    llm_gateway: Optional[Any] = None,
    min_faithfulness: Optional[float] = None,
    max_hallucination_rate: Optional[float] = None,
    min_answer_relevance: Optional[float] = None,
) -> EvalReport:
    samples = load_eval_dataset(dataset_path)
    evaluator_used = mode

    if not samples:
        report = EvalReport(
            sample_count=0,
            avg_faithfulness=0.0,
            avg_answer_relevance=0.0,
            avg_context_coverage=0.0,
            avg_retrieval_precision=0.0,
            avg_hallucination_rate=0.0,
            evaluator=evaluator_used,
            details=[],
        )
    else:
        details: Optional[List[SampleEvaluation]] = None
        if mode == "ragas":
            details = _run_ragas_library(samples)
            if details is None:
                if llm_gateway is not None:
                    logger.info("ragas package not installed; falling back to llm_judge evaluator.")
                    evaluator_used = "llm_judge"
                    details = [_score_sample_llm_judge(s, llm_gateway) for s in samples]
                else:
                    logger.info("ragas package not installed; falling back to heuristic evaluator.")
                    evaluator_used = "heuristic"
                    details = [_score_sample_heuristic(s) for s in samples]
        elif mode == "llm_judge":
            if llm_gateway is None:
                from ingestion.jobs.batch_ingest import build_llm_gateway

                llm_gateway = build_llm_gateway()
            details = [_score_sample_llm_judge(s, llm_gateway) for s in samples]
        else:
            details = [_score_sample_heuristic(s) for s in samples]

        n = len(details)
        report = EvalReport(
            sample_count=n,
            avg_faithfulness=round(sum(d.faithfulness for d in details) / n, 4),
            avg_answer_relevance=round(sum(d.answer_relevance for d in details) / n, 4),
            avg_context_coverage=round(sum(d.context_coverage for d in details) / n, 4),
            avg_retrieval_precision=round(sum(d.retrieval_precision for d in details) / n, 4),
            avg_hallucination_rate=round(sum(d.hallucination_rate for d in details) / n, 4),
            evaluator=evaluator_used,
            details=details,
        )

    report = _apply_quality_gates(
        report,
        min_faithfulness=min_faithfulness,
        max_hallucination_rate=max_hallucination_rate,
        min_answer_relevance=min_answer_relevance,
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
    parser.add_argument(
        "--mode",
        default="heuristic",
        choices=["heuristic", "llm_judge", "ragas"],
        help="Evaluation backend: heuristic (offline), llm_judge (LLMGateway), or ragas.",
    )
    parser.add_argument("--min_faithfulness", type=float, default=None, help="CI gate: minimum average faithfulness.")
    parser.add_argument("--max_hallucination_rate", type=float, default=None, help="CI gate: maximum average hallucination rate.")
    parser.add_argument("--min_answer_relevance", type=float, default=None, help="CI gate: minimum average answer relevance.")
    args = parser.parse_args()

    report = run_evaluation(
        args.dataset,
        output_path=args.output,
        mode=args.mode,
        min_faithfulness=args.min_faithfulness,
        max_hallucination_rate=args.max_hallucination_rate,
        min_answer_relevance=args.min_answer_relevance,
    )
    print(
        f"Evaluated {report.sample_count} samples ({report.evaluator}): "
        f"faithfulness={report.avg_faithfulness:.3f}, "
        f"answer_relevance={report.avg_answer_relevance:.3f}, "
        f"retrieval_precision={report.avg_retrieval_precision:.3f}, "
        f"hallucination_rate={report.avg_hallucination_rate:.3f}, "
        f"gate={'PASS' if report.passed_gate else 'FAIL'}"
    )
    if not report.passed_gate:
        for reason in report.gate_failures:
            print(f"  [GATE FAILED] {reason}")
        sys.exit(2)


if __name__ == "__main__":
    main()
