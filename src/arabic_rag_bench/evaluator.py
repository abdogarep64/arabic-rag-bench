"""Deterministic evaluation pipeline for already-produced RAG responses."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator

from .metrics import citation_precision, citation_recall, overlap_f1, retrieval_recall
from .models import BenchmarkCase, EvaluationConfig, EvaluationResult


def evaluate_case(case: BenchmarkCase, config: EvaluationConfig | None = None) -> EvaluationResult:
    """Evaluate retrieval and citation labels without calling an external model."""
    cfg = config or EvaluationConfig()
    ids = [document.id for document in case.documents]
    metrics = {
        "retrieval_recall": retrieval_recall(ids, case.relevant_ids, cfg.retrieval_k),
        "citation_precision": citation_precision(case.cited_ids, case.relevant_ids),
        "citation_recall": citation_recall(case.cited_ids, case.relevant_ids),
        "answer_overlap": overlap_f1(case.answer, case.reference_answer),
    }
    score = sum(metrics[name] * weight for name, weight in cfg.weights.items())
    warnings: list[str] = []
    unknown = case.cited_ids - set(ids)
    if unknown:
        warnings.append("Unknown citation IDs: " + ", ".join(sorted(unknown)))
    if not case.reference_answer.strip():
        warnings.append("No reference_answer: answer_overlap is neutral, not measured")
    if not case.relevant_ids:
        warnings.append("No relevant_ids: retrieval/citation recall are neutral")
    if case.target_dialect != "msa":
        warnings.append("Dialect requested but dialect consistency is not yet measured")
    if unknown:
        score = 0.0  # Invalid citations are a hard failure.
    complete = bool(case.relevant_ids and case.reference_answer.strip())
    return EvaluationResult(case.id, score, complete and not unknown and score >= cfg.min_score, metrics, tuple(warnings))


def read_cases(path: str | Path) -> Iterator[BenchmarkCase]:
    """Read and validate JSONL benchmark records with useful error locations."""
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                yield BenchmarkCase.from_dict(raw)
            except (json.JSONDecodeError, ValueError, TypeError) as exc:
                raise ValueError(f"Invalid benchmark at line {line_number}: {exc}") from exc


def evaluate_dataset(cases: Iterable[BenchmarkCase], config: EvaluationConfig | None = None) -> list[EvaluationResult]:
    cfg = config or EvaluationConfig()
    results = []
    seen = set()
    for case in cases:
        if case.id in seen:
            raise ValueError(f"Duplicate case ID: {case.id}")
        seen.add(case.id)
        results.append(evaluate_case(case, cfg))
    return results
