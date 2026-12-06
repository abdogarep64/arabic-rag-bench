"""CLI for reproducible JSONL audits and release regression checks."""
from __future__ import annotations

import argparse
import json
import sys

from .evaluator import evaluate_dataset, read_cases
from .models import EvaluationConfig
from .report import aggregate_results, compare_summaries, render_markdown


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="arabic-rag-bench", description="Audit Arabic RAG outputs offline")
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit", help="Audit a benchmark JSONL file")
    audit.add_argument("input", help="JSONL path")
    audit.add_argument("--format", choices=("markdown", "json"), default="markdown")
    audit.add_argument("--fail-under", type=float, default=0.7, help="Minimum mean score, 0..1")
    audit.add_argument("--retrieval-k", type=int, default=5)
    compare = commands.add_parser("compare", help="Compare two benchmark JSONL outputs")
    compare.add_argument("baseline")
    compare.add_argument("candidate")
    compare.add_argument("--tolerance", type=float, default=0.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        if args.command == "audit":
            cfg = EvaluationConfig(min_score=args.fail_under, retrieval_k=args.retrieval_k)
            results = evaluate_dataset(read_cases(args.input), cfg)
            summary = aggregate_results(results)
            if args.format == "markdown":
                print(render_markdown(results))
            else:
                print(json.dumps({"summary": summary, "cases": [r.as_dict() for r in results]}, ensure_ascii=False, indent=2))
            return 0 if summary["mean_score"] is not None and summary["mean_score"] >= args.fail_under and all(r.passed for r in results) else 1
        baseline_cases = list(read_cases(args.baseline))
        candidate_cases = list(read_cases(args.candidate))
        def labels(cases):
            return {c.id: (c.question, c.relevant_ids, c.reference_answer, c.target_dialect) for c in cases}
        if labels(baseline_cases) != labels(candidate_cases):
            raise ValueError("Baseline and candidate must have matching case IDs and reference labels")
        baseline = aggregate_results(evaluate_dataset(baseline_cases))
        candidate = aggregate_results(evaluate_dataset(candidate_cases))
        comparison = compare_summaries(baseline, candidate, args.tolerance)
        print(json.dumps(comparison, ensure_ascii=False, indent=2))
        return 1 if comparison["regression"] else 0
    except (OSError, ValueError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
