from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "evals" / "golden_dataset.json"
DEFAULT_CATEGORY_INDEXES = {
    "detection": "detection_cases.json",
    "reasoning": "reasoning_cases.json",
    "tool": "tool_cases.json",
    "reliability": "reliability_cases.json",
    "data_validation": "data_validation_cases.json",
}
SUPPORTED_CATEGORIES = set(DEFAULT_CATEGORY_INDEXES)


class EvaluationDatasetError(ValueError):
    """Raised when an evaluation dataset is malformed."""


def load_golden_dataset(
    path: str | Path = DEFAULT_DATASET_PATH,
) -> dict[str, Any]:
    dataset_path = Path(path)
    try:
        with dataset_path.open(encoding="utf-8") as file:
            dataset = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        raise EvaluationDatasetError(
            f"Unable to load evaluation dataset: {dataset_path}"
        ) from error

    if not isinstance(dataset, dict) or not isinstance(
        dataset.get("cases"), list
    ):
        raise EvaluationDatasetError(
            "Dataset must be an object containing a cases array."
        )

    seen_ids = set()
    required_fields = {
        "id",
        "description",
        "category",
        "expected_behavior",
        "scoring_criteria",
    }
    for index, case in enumerate(dataset["cases"]):
        if not isinstance(case, dict):
            raise EvaluationDatasetError(
                f"Case at index {index} must be an object."
            )
        missing = required_fields - set(case)
        if missing:
            raise EvaluationDatasetError(
                f"Case at index {index} is missing fields: "
                f"{sorted(missing)}."
            )
        case_id = case["id"]
        if not isinstance(case_id, str) or not case_id.strip():
            raise EvaluationDatasetError(
                f"Case at index {index} must have a non-empty string id."
            )
        if case_id in seen_ids:
            raise EvaluationDatasetError(
                f"Duplicate evaluation case id: {case_id}."
            )
        seen_ids.add(case_id)
        category = case["category"]
        if (
            not isinstance(category, str)
            or category not in SUPPORTED_CATEGORIES
        ):
            raise EvaluationDatasetError(
                f"Unsupported category in case {case_id}."
            )
        if not isinstance(case["description"], str) or not isinstance(
            case["expected_behavior"], str
        ):
            raise EvaluationDatasetError(
                f"Case {case_id} descriptions must be strings."
            )
        if not isinstance(case["scoring_criteria"], Mapping):
            raise EvaluationDatasetError(
                f"Case {case_id} scoring_criteria must be an object."
            )
        if "input" not in case and "query" not in case:
            raise EvaluationDatasetError(
                f"Case {case_id} must provide input or query."
            )
        if category in {"detection", "reasoning", "data_validation"} and not isinstance(
            case.get("input"), Mapping
        ):
            raise EvaluationDatasetError(
                f"Case {case_id} must provide an input object."
            )
        if category in {"tool", "reliability"} and (
            not isinstance(case.get("query"), str)
            or not case["query"].strip()
        ):
            raise EvaluationDatasetError(
                f"Case {case_id} must provide a non-empty query."
            )

    return dataset


def load_category_indexes(
    dataset: Mapping[str, Any],
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
) -> dict[str, list[str]]:
    index_root = Path(dataset_path).parent
    cases_by_id = {
        case["id"]: case
        for case in dataset["cases"]
    }
    indexes = {}

    for category, filename in DEFAULT_CATEGORY_INDEXES.items():
        path = index_root / filename
        try:
            with path.open(encoding="utf-8") as file:
                index = json.load(file)
        except (OSError, json.JSONDecodeError) as error:
            raise EvaluationDatasetError(
                f"Unable to load {category} case index: {path}"
            ) from error
        case_ids = index.get("case_ids") if isinstance(index, dict) else None
        if (
            not isinstance(index, dict)
            or index.get("category") != category
            or not isinstance(case_ids, list)
            or any(not isinstance(case_id, str) for case_id in case_ids)
            or len(case_ids) != len(set(case_ids))
        ):
            raise EvaluationDatasetError(
                f"Invalid case index for category {category}."
            )
        for case_id in case_ids:
            case = cases_by_id.get(case_id)
            if case is None or case.get("category") != category:
                raise EvaluationDatasetError(
                    f"Case index {filename} references invalid case {case_id}."
                )
        indexes[category] = case_ids

    indexed_ids = [
        case_id for case_ids in indexes.values() for case_id in case_ids
    ]
    if len(indexed_ids) != len(set(indexed_ids)):
        raise EvaluationDatasetError(
            "A case id may appear in only one category index."
        )
    unindexed = set(cases_by_id) - set(indexed_ids)
    if unindexed:
        raise EvaluationDatasetError(
            f"Golden dataset cases are missing category indexes: "
            f"{sorted(unindexed)}."
        )
    return indexes


def cases_for_category(
    dataset: Mapping[str, Any],
    case_ids: list[str],
) -> list[dict[str, Any]]:
    cases_by_id = {case["id"]: case for case in dataset["cases"]}
    return [cases_by_id[case_id] for case_id in case_ids]
