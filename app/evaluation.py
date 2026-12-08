import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable


@dataclass(frozen=True)
class LabeledCase:
    text: str
    risk_label: str
    category_label: str


@dataclass(frozen=True)
class ClassificationMetrics:
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    labels: tuple[str, ...]
    confusion_matrix: tuple[tuple[int, ...], ...]
    category_accuracy: float
    category_precision_macro: float
    category_recall_macro: float
    category_f1_macro: float
    category_labels: tuple[str, ...]
    category_confusion_matrix: tuple[tuple[int, ...], ...]
    case_count: int


def _macro_scores(
    expected: list[str],
    predicted: list[str],
    labels: tuple[str, ...],
) -> tuple[float, float, float]:
    precision_scores = []
    recall_scores = []
    f1_scores = []
    for label in labels:
        true_positive = sum(
            actual == label and guess == label
            for actual, guess in zip(expected, predicted)
        )
        false_positive = sum(
            actual != label and guess == label
            for actual, guess in zip(expected, predicted)
        )
        false_negative = sum(
            actual == label and guess != label
            for actual, guess in zip(expected, predicted)
        )
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        precision_scores.append(precision)
        recall_scores.append(recall)
        f1_scores.append(
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
    return (
        sum(precision_scores) / len(labels),
        sum(recall_scores) / len(labels),
        sum(f1_scores) / len(labels),
    )


def evaluate_classification(
    cases: Iterable[LabeledCase],
    predict: Callable[[str], tuple[str, str]],
) -> ClassificationMetrics:
    """Measure observed classification metrics using supplied labels and predictions."""
    examples = list(cases)
    if not examples:
        raise ValueError("At least one labeled evaluation case is required.")
    if any(not case.text.strip() for case in examples):
        raise ValueError("Evaluation texts cannot be empty.")
    if any(
        not case.risk_label.strip() or not case.category_label.strip()
        for case in examples
    ):
        raise ValueError("Each case must include risk and category labels.")

    expected_risk = [case.risk_label for case in examples]
    predicted_risk = []
    expected_category = [case.category_label for case in examples]
    predicted_category = []
    for case in examples:
        risk, category = predict(case.text)
        predicted_risk.append(risk)
        predicted_category.append(category)

    labels = tuple(sorted(set(expected_risk) | set(predicted_risk)))
    matrix = _confusion_matrix(expected_risk, predicted_risk, labels)
    precision, recall, f1 = _macro_scores(
        expected_risk, predicted_risk, labels
    )
    category_labels = tuple(
        sorted(set(expected_category) | set(predicted_category))
    )
    category_precision, category_recall, category_f1 = _macro_scores(
        expected_category, predicted_category, category_labels
    )
    count = len(examples)
    return ClassificationMetrics(
        accuracy=sum(
            actual == guess
            for actual, guess in zip(expected_risk, predicted_risk)
        )
        / count,
        precision_macro=precision,
        recall_macro=recall,
        f1_macro=f1,
        labels=labels,
        confusion_matrix=matrix,
        category_accuracy=sum(
            actual == guess
            for actual, guess in zip(expected_category, predicted_category)
        )
        / count,
        category_precision_macro=category_precision,
        category_recall_macro=category_recall,
        category_f1_macro=category_f1,
        category_labels=category_labels,
        category_confusion_matrix=_confusion_matrix(
            expected_category,
            predicted_category,
            category_labels,
        ),
        case_count=count,
    )


def _confusion_matrix(
    expected: list[str],
    predicted: list[str],
    labels: tuple[str, ...],
) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(
            sum(
                actual == expected_label and guess == predicted_label
                for actual, guess in zip(expected, predicted)
            )
            for predicted_label in labels
        )
        for expected_label in labels
    )


def load_labeled_dataset(path: str | Path) -> list[LabeledCase]:
    """Load a user-provided CSV or JSONL dataset with text/risk/category labels."""
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Labeled dataset not found: {dataset_path}")
    if dataset_path.suffix.lower() == ".csv":
        with dataset_path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
    elif dataset_path.suffix.lower() in {".jsonl", ".ndjson"}:
        rows = []
        with dataset_path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON on dataset line {line_number}."
                    ) from exc
                if not isinstance(value, dict):
                    raise ValueError(
                        f"Dataset line {line_number} must be a JSON object."
                    )
                rows.append(value)
    else:
        raise ValueError("Labeled datasets must be .csv or .jsonl files.")

    cases = []
    for row_number, row in enumerate(rows, start=1):
        values = (row.get("text"), row.get("risk_label"), row.get("category_label"))
        if not all(isinstance(value, str) for value in values):
            raise ValueError(
                f"Dataset row {row_number} must include string text, risk_label, and category_label fields."
            )
        text, risk_label, category_label = values
        cases.append(
            LabeledCase(
                text=text,
                risk_label=risk_label.strip(),
                category_label=category_label.strip(),
            )
        )
    if not cases:
        raise ValueError("The labeled dataset contains no cases.")
    return cases
