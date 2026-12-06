"""Human-readable reporting and summary for RAG quality regressions."""
from __future__ import annotations

from .models import EvaluationResult


def aggregate_results(results: list[EvaluationResult]) -> dict:
    """Aggregate scores without inventing measurements for empty datasets."""
    if not results:
        return {"total": 0, "passed": 0, "pass_rate": None, "mean_score": None, "metrics": {}}
    metric_keys = sorted(results[0].metrics)
    return {
        "total": len(results),
        "passed": sum(item.passed for item in results),
        "pass_rate": sum(item.passed for item in results) / len(results),
        "mean_score": sum(item.score for item in results) / len(results),
        "metrics": {key: sum(item.metrics[key] for item in results) / len(results) for key in metric_keys},
    }


def render_markdown(results: list[EvaluationResult], title: str = "Arabic RAG Benchmark") -> str:
    summary = aggregate_results(results)
    avg = "N/A" if summary["mean_score"] is None else f'{summary["mean_score"]:.3f}'
    lines = [f"# {title}", "", f'- Cases: {summary["total"]}',
             f'- Passed: {summary["passed"]}', f'- Mean score: {avg}', "",
             "| Case | Score | Passed | Warnings |", "| --- | ---: | :---: | --- |"]
    for item in results:
        warning = "; ".join(item.warnings).replace("|", "\\|")
        lines.append(f"| {item.id} | {item.score:.3f} | {'Yes' if item.passed else 'No'} | {warning} |")
    return "\n".join(lines) + "\n"


def compare_summaries(baseline: dict, candidate: dict, tolerance: float = 0.0) -> dict:
    """Compare independently computed summaries, measuring score change."""
    if tolerance < 0:
        raise ValueError("tolerance must be non-negative")
    if baseline.get("mean_score") is None or candidate.get("mean_score") is None:
        raise ValueError("Both benchmarks must have at least one case")
    change = candidate["mean_score"] - baseline["mean_score"]
    return {"baseline": baseline["mean_score"], "candidate": candidate["mean_score"],
            "delta": change, "regression": change < -tolerance}
