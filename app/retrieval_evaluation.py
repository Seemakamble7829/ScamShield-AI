import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from app.knowledge_base import RetrievedChunk


@dataclass(frozen=True)
class RetrievalCase:
    query: str
    relevant_sources: frozenset[str]


@dataclass(frozen=True)
class RetrievalEvaluation:
    precision_at_k: float
    recall_at_k: float
    mean_reciprocal_rank: float
    case_count: int


def load_retrieval_dataset(path: str | Path) -> list[RetrievalCase]:
    """Load locally labeled query/relevant-source cases from CSV or JSONL."""
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Retrieval evaluation dataset not found: {dataset_path}"
        )
    if dataset_path.suffix.lower() == ".csv":
        with dataset_path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        normalized_rows = [
            {
                "query": row.get("query"),
                "relevant_sources": (
                    row.get("relevant_sources", "").split(";")
                    if row.get("relevant_sources")
                    else []
                ),
            }
            for row in rows
        ]
    elif dataset_path.suffix.lower() in {".jsonl", ".ndjson"}:
        normalized_rows = []
        with dataset_path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON on retrieval dataset line {line_number}."
                    ) from exc
                if not isinstance(value, dict):
                    raise ValueError(
                        f"Retrieval dataset line {line_number} must be a JSON object."
                    )
                normalized_rows.append(value)
    else:
        raise ValueError("Retrieval datasets must be .csv or .jsonl files.")

    cases = []
    for row_number, row in enumerate(normalized_rows, start=1):
        query = row.get("query")
        relevant_sources = row.get("relevant_sources")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                f"Retrieval dataset row {row_number} needs a non-empty query."
            )
        if not isinstance(relevant_sources, (list, tuple, set)):
            raise ValueError(
                f"Retrieval dataset row {row_number} needs a list of relevant_sources."
            )
        normalized_sources = frozenset(
            source.strip()
            for source in relevant_sources
            if isinstance(source, str) and source.strip()
        )
        if not normalized_sources:
            raise ValueError(
                f"Retrieval dataset row {row_number} needs at least one relevant source."
            )
        cases.append(RetrievalCase(query, normalized_sources))
    if not cases:
        raise ValueError("The retrieval evaluation dataset contains no cases.")
    return cases


def evaluate_retrieval(
    cases: list[RetrievalCase],
    search: Callable[[str, int], list[RetrievedChunk]],
    k: int = 5,
) -> RetrievalEvaluation:
    """Measure source-level precision@k, recall@k, and reciprocal rank."""
    if k <= 0:
        raise ValueError("k must be greater than zero.")
    if not cases:
        raise ValueError("At least one retrieval evaluation case is required.")

    precision_total = 0.0
    recall_total = 0.0
    reciprocal_rank_total = 0.0
    for case in cases:
        if not case.query.strip():
            raise ValueError("Evaluation queries cannot be empty.")
        if not case.relevant_sources:
            raise ValueError("Each case must include at least one relevant source.")

        retrieved = search(case.query, k)
        retrieved_sources = list(dict.fromkeys(result.source for result in retrieved))[:k]
        relevant_hits = {
            source for source in retrieved_sources if source in case.relevant_sources
        }
        precision_total += len(relevant_hits) / k
        recall_total += len(relevant_hits) / len(case.relevant_sources)
        reciprocal_rank_total += next(
            (
                1 / rank
                for rank, source in enumerate(retrieved_sources, start=1)
                if source in case.relevant_sources
            ),
            0.0,
        )

    case_count = len(cases)
    return RetrievalEvaluation(
        precision_at_k=precision_total / case_count,
        recall_at_k=recall_total / case_count,
        mean_reciprocal_rank=reciprocal_rank_total / case_count,
        case_count=case_count,
    )
