"""Typed benchmark records and strict data validation."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Document:
    id: str
    text: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Document":
        if not isinstance(data, dict):
            raise ValueError("Document must be an object")
        identifier, text = data.get("id"), data.get("text")
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError("Document.id must be a non-empty string")
        if not isinstance(text, str):
            raise ValueError("Document.text must be a string")
        return cls(id=identifier, text=text)


@dataclass(frozen=True)
class BenchmarkCase:
    id: str
    question: str
    answer: str
    documents: tuple[Document, ...]
    relevant_ids: frozenset[str]
    cited_ids: frozenset[str]
    reference_answer: str = ""
    target_dialect: str = "msa"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BenchmarkCase":
        if not isinstance(data, dict):
            raise ValueError("Benchmark case must be an object")
        case_id = data.get("id")
        question = data.get("question")
        answer = data.get("answer")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("Case.id must be a non-empty string")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Case {case_id}: question must be a non-empty string")
        if not isinstance(answer, str):
            raise ValueError(f"Case {case_id}: answer must be a string")
        docs_raw = data.get("documents", [])
        if not isinstance(docs_raw, list):
            raise ValueError(f"Case {case_id}: documents must be a list")
        docs = tuple(Document.from_dict(item) for item in docs_raw)
        ids = [doc.id for doc in docs]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Case {case_id}: duplicate document IDs")

        def id_set(field_name: str) -> frozenset[str]:
            value = data.get(field_name, [])
            if not isinstance(value, list) or any(not isinstance(x, str) for x in value):
                raise ValueError(f"Case {case_id}: {field_name} must be a list of strings")
            return frozenset(value)

        relevant_ids = id_set("relevant_ids")
        cited_ids = id_set("cited_ids")
        if not relevant_ids.issubset(set(ids)):
            raise ValueError(f"Case {case_id}: relevant_ids must refer to supplied documents")
        reference = data.get("reference_answer", "")
        if not isinstance(reference, str):
            raise ValueError(f"Case {case_id}: reference_answer must be a string")
        dialect = data.get("target_dialect", "msa")
        if dialect not in {"msa", "egyptian", "gulf", "levantine"}:
            raise ValueError(f"Case {case_id}: unsupported target_dialect")
        return cls(
            id=case_id, question=question, answer=answer, documents=docs,
            relevant_ids=relevant_ids, cited_ids=cited_ids,
            reference_answer=reference, target_dialect=dialect,
        )


@dataclass(frozen=True)
class EvaluationConfig:
    retrieval_k: int = 5
    min_score: float = 0.7
    weights: dict[str, float] = field(default_factory=lambda: {
        "retrieval_recall": 0.30,
        "citation_precision": 0.25,
        "citation_recall": 0.15,
        "answer_overlap": 0.30,
    })

    def __post_init__(self) -> None:
        if self.retrieval_k < 1:
            raise ValueError("retrieval_k must be at least 1")
        if not 0 <= self.min_score <= 1:
            raise ValueError("min_score must be in [0, 1]")
        if not self.weights or any(w < 0 for w in self.weights.values()):
            raise ValueError("weights must be non-negative")
        if abs(sum(self.weights.values()) - 1) > 1e-9:
            raise ValueError("weights must sum to 1")
        if set(self.weights) != {
            "retrieval_recall", "citation_precision", "citation_recall", "answer_overlap"
        }:
            raise ValueError("weights must specify all supported metrics")


@dataclass(frozen=True)
class EvaluationResult:
    id: str
    score: float
    passed: bool
    metrics: dict[str, float]
    warnings: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "score": round(self.score, 4), "passed": self.passed,
                "metrics": {k: round(v, 4) for k, v in self.metrics.items()},
                "warnings": list(self.warnings)}
