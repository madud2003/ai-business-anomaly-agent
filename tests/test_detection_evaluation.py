import unittest

from src.evaluation.dataset_loader import (
    DEFAULT_DATASET_PATH,
    cases_for_category,
    load_golden_dataset,
)
from src.evaluation.detection_evaluator import evaluate_detection_case


class DetectionEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dataset = load_golden_dataset(DEFAULT_DATASET_PATH)
        cls.cases = cases_for_category(
            dataset,
            [
                case["id"]
                for case in dataset["cases"]
                if case["category"] == "detection"
            ],
        )

    def test_compares_existing_detectors_on_same_labels(self):
        results = [evaluate_detection_case(case) for case in self.cases]
        self.assertTrue(all(result["passed"] for result in results))
        detector_names = set(results[0]["metrics_by_detector"])
        self.assertEqual(
            detector_names,
            {"rolling_zscore", "mad", "hybrid", "percentage_deviation"},
        )
        self.assertTrue(all(
            set(result["labels"])
            == set(result["detector_predictions"]["hybrid"])
            for result in results
        ))

    def test_constant_baseline_is_moderate_for_hybrid(self):
        case = next(
            case for case in self.cases
            if case["id"] == "detect-isolated-percentage-vote"
        )
        result = evaluate_detection_case(case)
        hybrid = result["severities_by_detector"]["hybrid"]
        severity = next(
            item["severity"]
            for item in hybrid
            if item["metric"] == "revenue" and item["index"] == 8
        )
        self.assertEqual(severity, "Moderate")
        self.assertTrue(result["passed"])

    def test_malformed_detection_input_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_detection_case({
                "id": "bad",
                "input": {
                    "metric": "revenue",
                    "values": [100, 120],
                    "ground_truth": [False],
                },
                "expected_anomalies": [],
            })


if __name__ == "__main__":
    unittest.main()
