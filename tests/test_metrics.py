import unittest
from arabic_rag_bench.metrics import (
    normalize, tokens, retrieval_recall, citation_precision, citation_recall, overlap_f1,
)


class MetricsTests(unittest.TestCase):
    def test_arabic_normalization(self):
        self.assertEqual(normalize("أَسْئِلَة وإجابات"), "اسئلة واجابات")

    def test_arabic_tokenizer(self):
        self.assertEqual(tokens("سؤال! جواب 42"), ["سؤال", "جواب", "42"])

    def test_retrieval_recall_at_k(self):
        self.assertEqual(retrieval_recall(["a", "b", "c"], frozenset({"b", "c"}), 2), 0.5)

    def test_retrieval_empty_relevance(self):
        self.assertEqual(retrieval_recall([], frozenset(), 5), 1)

    def test_citation_precision(self):
        self.assertEqual(citation_precision(frozenset({"a", "x"}), frozenset({"a"})), 0.5)

    def test_citation_recall(self):
        self.assertEqual(citation_recall(frozenset({"a"}), frozenset({"a", "b"})), 0.5)

    def test_overlap_exact(self):
        self.assertEqual(overlap_f1("الجواب صحيح", "الجواب صحيح"), 1)

    def test_overlap_disjoint(self):
        self.assertEqual(overlap_f1("نعم", "لا"), 0)

    def test_overlap_neutral_when_missing_reference(self):
        self.assertEqual(overlap_f1("الجواب", ""), 1)

    def test_negative_k(self):
        with self.assertRaises(ValueError):
            retrieval_recall(["a"], frozenset({"a"}), 0)
