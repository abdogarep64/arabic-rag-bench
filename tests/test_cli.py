import json
import tempfile
import unittest
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO

from arabic_rag_bench.cli import main


class CLITests(unittest.TestCase):
    def test_cli_audit(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "benchmark.jsonl"
            path.write_text(json.dumps({"id": "1", "question": "test", "answer": "نعم",
                "documents": [{"id": "d1", "text": "نعم"}], "relevant_ids": ["d1"],
                "cited_ids": ["d1"], "reference_answer": "نعم"}, ensure_ascii=False), encoding="utf-8")
            stdout = StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["audit", str(path), "--format", "json"]), 0)
            self.assertEqual(json.loads(stdout.getvalue())["summary"]["total"], 1)

    def test_cli_rejects_mismatched_cases(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b = Path(folder)/"a.jsonl", Path(folder)/"b.jsonl"
            a.write_text(json.dumps({"id":"a", "question":"q", "answer":"a"}))
            b.write_text(json.dumps({"id":"b", "question":"q", "answer":"a"}))
            with redirect_stderr(StringIO()):
                self.assertEqual(main(["compare", str(a), str(b)]), 2)

    def test_cli_bad_file(self):
        stderr = StringIO()
        with redirect_stderr(stderr):
            self.assertEqual(main(["audit", "/no/such/file.jsonl"]), 2)
        self.assertIn("Error:", stderr.getvalue())

    def test_cli_invalid_threshold(self):
        stderr = StringIO()
        with redirect_stderr(stderr):
            self.assertEqual(main(["audit", "irrelevant", "--fail-under", "1.2"]), 2)
