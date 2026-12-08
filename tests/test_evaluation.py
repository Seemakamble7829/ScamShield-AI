import tempfile
import unittest
from pathlib import Path

from app.evaluation import (
    LabeledCase,
    evaluate_classification,
    load_labeled_dataset,
)


class ClassificationEvaluationTests(unittest.TestCase):
    def test_computes_risk_and_category_metrics_from_mock_predictions(self):
        cases = [
            LabeledCase("one", "High", "phishing"),
            LabeledCase("two", "Low", "unclear"),
            LabeledCase("three", "Medium", "investment"),
        ]
        predictions = {
            "one": ("High", "phishing"),
            "two": ("High", "unclear"),
            "three": ("Medium", "investment"),
        }
        result = evaluate_classification(cases, predictions.__getitem__)

        self.assertEqual(result.case_count, 3)
        self.assertAlmostEqual(result.accuracy, 2 / 3)
        self.assertAlmostEqual(result.category_accuracy, 1)
        self.assertEqual(result.labels, ("High", "Low", "Medium"))
        self.assertEqual(result.confusion_matrix[0], (1, 0, 0))
        self.assertEqual(result.category_f1_macro, 1)

    def test_loads_user_provided_labeled_csv(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset = Path(temp_dir) / "labeled.csv"
            dataset.write_text(
                "text,risk_label,category_label\nsample,Low,unclear\n",
                encoding="utf-8",
            )
            cases = load_labeled_dataset(dataset)
        self.assertEqual(
            cases,
            [LabeledCase("sample", "Low", "unclear")],
        )

    def test_rejects_empty_dataset_and_missing_labels(self):
        with self.assertRaisesRegex(ValueError, "At least one"):
            evaluate_classification([], lambda _: ("Low", "unclear"))
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset = Path(temp_dir) / "missing.csv"
            dataset.write_text("text,risk_label\nsample,Low\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "category_label"):
                load_labeled_dataset(dataset)


if __name__ == "__main__":
    unittest.main()
