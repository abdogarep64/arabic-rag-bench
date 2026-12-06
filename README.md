# Arabic RAG Bench

[![Python CI](https://github.com/abdogarep64/arabic-rag-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/abdogarep64/arabic-rag-bench/actions/workflows/ci.yml)

**An open-source, offline benchmark toolkit for Arabic retrieval-augmented generation (RAG) systems.**

Arabic RAG Bench evaluates *previously generated* answers and their retrieved source documents using deterministic, explainable metrics. It helps engineering teams detect retrieval regressions and citation problems while avoiding the cost and unreliability of an LLM judge in baseline CI.

## Features

- Retrieval Recall@k against labeled relevant documents.
- Citation precision and recall against reference relevance labels.
- Unknown-document citation detection with hard failure.
- Token-level F1 with normalization of common Arabic orthographic variants.
- JSONL benchmark ingestion with descriptive validation errors.
- Python SDK and CLI with JSON or Markdown reports.
- Baseline-versus-candidate regression comparison and nonzero CI exit codes.
- Zero runtime dependencies; supports Python 3.10+.
- Reproducible synthetic Arabic examples, useful for getting started.

## Install (from source)

```sh
python -m pip install -e .
```

For registry releases, see [PyPI](https://pypi.org/project/arabic-rag-bench/). The source tree may be ahead of the published version.

## Quickstart

```sh
arabic-rag-bench audit examples/sample.jsonl --format markdown --fail-under 0.7
arabic-rag-bench audit examples/sample.jsonl --format json
arabic-rag-bench compare examples/sample.jsonl examples/sample.jsonl
python -m unittest discover -s tests -v
```

## Python SDK

```python
from arabic_rag_bench import BenchmarkCase, evaluate_case

case = BenchmarkCase.from_dict({
    "id": "return-policy",
    "question": "ينفع أرجّع الطلب؟",
    "answer": "تقدر ترجّعه خلال أسبوع.",
    "reference_answer": "تقدر ترجّعه خلال أسبوع.",
    "documents": [{"id": "policy", "text": "الاسترجاع خلال 7 أيام."}],
    "relevant_ids": ["policy"],
    "cited_ids": ["policy"],
    "target_dialect": "egyptian",
})
print(evaluate_case(case).as_dict())
```

## Benchmark format

Each JSONL line must be a JSON object containing `id`, `question`, `answer`, `documents` (ordered retrieval results, each with `id` and `text`), `relevant_ids`, and `cited_ids`. Optional: `reference_answer` and `target_dialect` (`msa`, `egyptian`, `gulf`, `levantine`).

**Important:** `cited_ids` are structured references supplied by your RAG pipeline, not inferred from answer prose. If no reference answer or relevance labels exist, some metrics take neutral values and emit warnings. Incomplete cases cannot pass. Relevant IDs may refer to documents that were not retrieved, so retrieval misses can be measured. Audit exits nonzero if any case fails or the mean is below the threshold. Compare requires identical case IDs, questions, reference answers, relevance labels and dialect targets. This does **not** prove answer quality.

## Limitations and research ethics

This first release **does not** verify factual grounding or faithful claim-level citation support, and it does **not** yet measure dialect consistency. Lexical overlap is not semantic equivalence. The examples are synthetic; no real-world adoption, validated accuracy, downloads, contributors, external dependents, or Anthropic eligibility is claimed. See [evaluation methodology](docs/METHODOLOGY.md).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for reproducing tests and proposing improvements. Code was developed with AI assistance and should be reviewed by human maintainers.

## License

MIT — Copyright (c) 2026 Abdelwahab Gharib.
