"""Arabic RAG Bench: deterministic RAG quality evaluation."""

from .models import BenchmarkCase, Document, EvaluationConfig, EvaluationResult
from .evaluator import evaluate_case, evaluate_dataset
from .report import aggregate_results, render_markdown

__version__ = "0.1.1"
__all__ = [
    "BenchmarkCase", "Document", "EvaluationConfig", "EvaluationResult",
    "evaluate_case", "evaluate_dataset", "aggregate_results", "render_markdown",
]
