import tempfile
import unittest
from pathlib import Path

from arabic_rag_bench import BenchmarkCase, EvaluationConfig, evaluate_case, evaluate_dataset
from arabic_rag_bench.evaluator import read_cases
from arabic_rag_bench.report import aggregate_results, render_markdown, compare_summaries


def sample(**overrides):
    data = {"id": "eg-1", "question": "إيه سياسة الاسترجاع؟", "answer": "الاسترجاع خلال أسبوع",
            "documents": [{"id": "p1", "text": "الاسترجاع خلال أسبوع"}, {"id": "p2", "text": "التوصيل خلال يومين"}],
            "relevant_ids": ["p1"], "cited_ids": ["p1"], "reference_answer": "الاسترجاع خلال أسبوع", "target_dialect": "egyptian"}
    data.update(overrides)
    return BenchmarkCase.from_dict(data)


class EvaluationTests(unittest.TestCase):
    def test_perfect_case(self):
        result = evaluate_case(sample())
        self.assertEqual(result.score, 1)
        self.assertTrue(result.passed)

    def test_bad_citation(self):
        result = evaluate_case(sample(cited_ids=["nonexistent"]))
        self.assertEqual(result.score, 0)
        self.assertFalse(result.passed)
        self.assertIn("Unknown citation IDs", result.warnings[0])

    def test_missing_relevant_id(self):
        result = evaluate_case(sample(relevant_ids=["not-in-documents"]))
        self.assertEqual(result.metrics["retrieval_recall"], 0)
        self.assertFalse(result.passed)

    def test_incomplete_case_cannot_pass(self):
        self.assertFalse(evaluate_case(sample(reference_answer="")).passed)
        self.assertFalse(evaluate_case(sample(relevant_ids=[])).passed)

    def test_unknown_citation_at_zero_threshold(self):
        self.assertFalse(evaluate_case(sample(cited_ids=["bad"]), EvaluationConfig(min_score=0)).passed)

    def test_duplicate_case_ids(self):
        with self.assertRaisesRegex(ValueError, "Duplicate case ID"):
            evaluate_dataset([sample(), sample()])

    def test_nonfinite_weights(self):
        weights = dict(EvaluationConfig().weights)
        weights["answer_overlap"] = float("nan")
        with self.assertRaises(ValueError):
            EvaluationConfig(weights=weights)

    def test_duplicate_document_ids(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            sample(documents=[{"id": "a", "text": "x"}, {"id": "a", "text": "y"}])

    def test_invalid_weights(self):
        with self.assertRaisesRegex(ValueError, "sum to 1"):
            EvaluationConfig(weights={"retrieval_recall": 1.0, "citation_precision": 0.2,
                                      "citation_recall": 0.1, "answer_overlap": 0.1})

    def test_aggregate(self):
        results = evaluate_dataset([sample(), sample(id="eg-2", answer="لا", cited_ids=["bad"])])
        summary = aggregate_results(results)
        self.assertEqual(summary["total"], 2)
        self.assertEqual(summary["passed"], 1)
        self.assertAlmostEqual(summary["mean_score"], 0.5)

    def test_empty_summary(self):
        self.assertIsNone(aggregate_results([])["mean_score"])

    def test_markdown(self):
        self.assertIn("eg-1", render_markdown([evaluate_case(sample())]))

    def test_regression(self):
        result = compare_summaries({"mean_score": 0.9}, {"mean_score": 0.6})
        self.assertTrue(result["regression"])

    def test_read_bad_json(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "dataset.jsonl"
            path.write_text('{broken json}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 1"):
                list(read_cases(path))

    def test_read_good_json(self):
        import json
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "dataset.jsonl"
            path.write_text(json.dumps({"id": "1", "question": "س", "answer": "ج"}, ensure_ascii=False), encoding="utf-8")
            records = list(read_cases(path))
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].id, "1")

    def test_empty_citation_with_relevant_docs(self):
        self.assertFalse(evaluate_case(sample(cited_ids=[])).passed)
