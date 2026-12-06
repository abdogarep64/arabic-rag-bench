# Evaluation methodology

## What is evaluated

1. **Retrieval recall@k** = number of unique relevant IDs within the first k retrieved IDs divided by number of labeled relevant IDs.
2. **Citation precision** = cited IDs that are relevant divided by all cited IDs. Undeclared references are treated as an error.
3. **Citation recall** = labeled relevant IDs cited divided by number of labeled relevant IDs.
4. **Answer overlap** = unigram token F1 after basic Unicode NFKC normalization, stripping Arabic diacritics and normalizing Alif/Maqsura variants.

The default composite score is `0.30 * retrieval_recall + 0.25 * citation_precision + 0.15 * citation_recall + 0.30 * answer_overlap`.

**Interpretation:** The score is a *heuristic engineering gate*, not a measure of factual correctness, semantic equivalence, safety, dialect fidelity, or clinical appropriateness. Scores depend heavily on the relevance labels and reference answers in the benchmark. A generated answer can score highly while being wrong. Human review and task-specific testing remain essential.

## Empty-data semantics

When no relevant documents are supplied, retrieval recall and citation recall are reported as 1.0, with a warning. When no reference answer is provided, answer overlap is reported as 1.0, with a warning. Incomplete cases cannot pass the gate; the neutral values remain in the diagnostic score for compatibility. Relevant IDs are ground-truth labels and need not appear among retrieved documents. A benchmark with zero rows has a `null` mean score, not a false 100% pass rate.

## Regression testing

Use `arabic-rag-bench compare baseline.jsonl candidate.jsonl --tolerance 0.01`. This compares means and exits 1 if candidate mean decreases by more than tolerance. Case IDs and reference labels must match; duplicate IDs are rejected. Audit also requires every individual case to pass, so a high average cannot hide a failed case. The tool does not infer statistical significance.

## Roadmap

Potential future features: claim-level source attribution checks, a documented dialect evaluation model with a labeled held-out dataset, precision@k and nDCG, per-query paired comparisons, HTML dashboards, and optional integrations with Hugging Face and CI systems. Features listed here are **not implemented yet**.
