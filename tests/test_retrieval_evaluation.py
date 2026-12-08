import json
import tempfile
import unittest
from pathlib import Path

from app.knowledge_base import RetrievedChunk
from app.retrieval_evaluation import (
    RetrievalCase,
    evaluate_retrieval,
    load_retrieval_dataset,
)


class RetrievalEvaluationTests(unittest.TestCase):
    def test_computes_source_level_metrics_at_k(self):
        rankings = {
            "first query": [
                RetrievedChunk("text", "relevant.txt", 0, 0.1, "[1]"),
                RetrievedChunk("more text", "relevant.txt", 1, 0.2, "[2]"),
                RetrievedChunk("other", "other.txt", 0, 0.3, "[3]"),
            ],
            "second query": [
                RetrievedChunk("other", "other.txt", 0, 0.1, "[1]"),
                RetrievedChunk("relevant", "target.txt", 0, 0.2, "[2]"),
            ],
        }
        cases = [
            RetrievalCase("first query", frozenset({"relevant.txt"})),
            RetrievalCase("second query", frozenset({"target.txt"})),
        ]

        result = evaluate_retrieval(cases, lambda query, _: rankings[query], k=2)

        self.assertEqual(result.case_count, 2)
        self.assertEqual(result.precision_at_k, 0.5)
        self.assertEqual(result.recall_at_k, 1.0)
        self.assertEqual(result.mean_reciprocal_rank, 0.75)

    def test_rejects_empty_cases_and_invalid_k(self):
        with self.assertRaisesRegex(ValueError, "At least one"):
            evaluate_retrieval([], lambda _query, _k: [])
        with self.assertRaisesRegex(ValueError, "greater than zero"):
            evaluate_retrieval(
                [RetrievalCase("query", frozenset({"source.txt"}))],
                lambda _query, _k: [],
                k=0,
            )

    def test_rejects_cases_without_relevant_sources(self):
        with self.assertRaisesRegex(ValueError, "at least one relevant source"):
            evaluate_retrieval(
                [RetrievalCase("query", frozenset())],
                lambda _query, _k: [],
            )

    def test_loads_local_retrieval_dataset(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "queries.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "query": "how to verify a bank alert",
                        "relevant_sources": ["bank-safety.txt", "alerts.txt"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            cases = load_retrieval_dataset(path)
        self.assertEqual(len(cases), 1)
        self.assertEqual(
            cases[0].relevant_sources,
            frozenset({"bank-safety.txt", "alerts.txt"}),
        )


if __name__ == "__main__":
    unittest.main()
