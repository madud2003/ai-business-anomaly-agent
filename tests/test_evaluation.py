import json
from pathlib import Path
import tempfile
import unittest

from src.evaluation.evaluator import (
    DEFAULT_DATASET_PATH,
    EvaluationDatasetError,
    _evaluate_detection_case,
    load_golden_dataset,
    run_evaluation,
)
from src.evaluation.metrics import (
    calculate_accuracy,
    calculate_detection_metrics,
    calculate_f1,
    calculate_precision,
    calculate_recall,
)
from src.evaluation.scoring import (
    score_reasoning_case,
    score_reliability_expectations,
    score_tool_behavior,
)


class DetectionMetricTests(unittest.TestCase):
    def test_precision_recall_f1_and_accuracy(self):
        self.assertEqual(calculate_precision(2, 2), 0.5)
        self.assertEqual(calculate_recall(2, 2), 0.5)
        self.assertEqual(calculate_f1(2, 2, 2), 0.5)
        self.assertEqual(calculate_accuracy(2, 2, 2, 2), 0.5)

    def test_zero_division_returns_none(self):
        self.assertIsNone(calculate_precision(0, 0))
        self.assertIsNone(calculate_recall(0, 0))
        self.assertIsNone(calculate_f1(0, 0, 0))
        self.assertIsNone(calculate_accuracy(0, 0, 0, 0))

        result = calculate_detection_metrics(
            [False, False],
            [False, False],
        )
        self.assertEqual(result["metrics"]["accuracy"], 1.0)
        self.assertIsNone(result["metrics"]["precision"])
        self.assertIsNone(result["metrics"]["recall"])
        self.assertIn("precision", result["undefined_reasons"])

    def test_detection_metrics_counts_and_missing_ground_truth(self):
        result = calculate_detection_metrics(
            [True, False, True, False],
            [True, True, False, False],
        )
        self.assertEqual(
            result["confusion_matrix"],
            {
                "true_positives": 1,
                "false_positives": 1,
                "true_negatives": 1,
                "false_negatives": 1,
            },
        )
        self.assertEqual(result["metrics"]["f1"], 0.5)

        unavailable = calculate_detection_metrics(None, [True])
        self.assertIsNone(unavailable["sample_count"])
        self.assertIsNone(unavailable["metrics"]["precision"])
        self.assertIn("Ground-truth", unavailable["unavailable_reason"])

    def test_detection_metric_input_validation(self):
        with self.assertRaises(ValueError):
            calculate_detection_metrics([True], [False, True])
        with self.assertRaises(ValueError):
            calculate_detection_metrics([2], [False])


class ScoringTests(unittest.TestCase):
    def test_reasoning_rubric_returns_structured_scores(self):
        criteria = {
            "expected_patterns": ["Traffic-Conversion Mismatch"],
            "required_related_metrics": ["traffic", "conversion_rate"],
            "metric_terms": {
                "traffic": ["traffic"],
                "conversion_rate": ["conversion"],
            },
            "evidence_terms": ["traffic increased", "conversion rate declined"],
            "cautious_hypothesis_terms": ["may", "might"],
            "unsupported_claim_terms": ["proves"],
            "recommendation_terms": ["traffic sources", "checkout funnel"],
            "pass_threshold": 0.8,
        }
        findings = [{
            "pattern": "Traffic-Conversion Mismatch",
            "observation": (
                "Traffic increased while conversion rate declined."
            ),
            "hypothesis": "The traffic may be less qualified.",
            "recommendation": (
                "Review traffic sources and the checkout funnel."
            ),
        }]

        result = score_reasoning_case("reasoning-test", findings, criteria)
        self.assertTrue(result["passed"])
        self.assertEqual(result["total_score"], result["maximum_score"])
        self.assertEqual(len(result["criterion_scores"]), 8)
        self.assertIn("does not measure overall", result["scope_note"])

    def test_reasoning_rubric_rejects_unsupported_claim(self):
        criteria = {
            "expected_patterns": ["Pattern"],
            "required_related_metrics": [],
            "evidence_terms": ["observed"],
            "cautious_hypothesis_terms": ["may"],
            "unsupported_claim_terms": ["proves"],
            "recommendation_terms": ["review"],
        }
        findings = [{
            "pattern": "Pattern",
            "observation": "Observed evidence.",
            "hypothesis": "This proves the cause.",
            "recommendation": "Review the data.",
        }]
        result = score_reasoning_case("reasoning-test", findings, criteria)
        self.assertFalse(result["criterion_scores"][
            "avoid_unsupported_claims"
        ]["passed"])

    def test_tool_behavior_scoring(self):
        expected = {
            "tool_name": "get_metric_summary",
            "arguments": {"metric": "revenue"},
            "dispatcher_called": True,
            "tool_error": False,
        }
        result = score_tool_behavior(
            "tool-test",
            expected,
            {
                **expected,
                "tool_calls": [{
                    "name": "get_metric_summary",
                    "arguments": {"metric": "revenue"},
                }],
                "dispatcher_calls": [{
                    "name": "get_metric_summary",
                    "arguments": {"metric": "revenue"},
                }],
            },
            {
                "correct_tool": 1,
                "correct_arguments": 1,
                "dispatcher_behavior": 1,
                "controlled_error": 1,
            },
        )
        self.assertTrue(result["passed"])

    def test_reliability_expectation_scoring(self):
        result = score_reliability_expectations(
            "reliability-test",
            {
                "source": "llm_generated",
                "provider_calls": {"primary": 2, "fallback": 1},
                "failover_events": 1,
            },
            {
                "source": "llm_generated",
                "provider_calls": {"primary": 2, "fallback": 1},
                "failover_events": 1,
            },
        )
        self.assertTrue(result["passed"])
        self.assertEqual(result["maximum_score"], 3)


class EvaluationRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_directory = tempfile.TemporaryDirectory()
        cls.report_path = Path(cls.temp_directory.name) / "evaluation.json"
        cls.report = run_evaluation(report_path=cls.report_path)

    @classmethod
    def tearDownClass(cls):
        cls.temp_directory.cleanup()

    def test_dataset_load_and_case_count(self):
        dataset = load_golden_dataset(DEFAULT_DATASET_PATH)
        self.assertEqual(len(dataset["cases"]), 50)
        self.assertTrue(dataset["synthetic_data_only"])
        self.assertEqual(self.report["total_test_cases"], 50)

    def test_detection_evaluation(self):
        detection_cases = [
            item for item in self.report["per_test_results"]
            if item["category"] == "detection"
        ]
        self.assertEqual(len(detection_cases), 14)
        self.assertTrue(all(case["passed"] for case in detection_cases))
        self.assertEqual(
            self.report["detection_metrics"]["sample_count"],
            135,
        )
        self.assertEqual(
            self.report["detection_metrics"]["metrics"]["f1"],
            1.0,
        )
        self.assertIn("specificity", self.report["detection_metrics"]["metrics"])
        self.assertGreater(
            self.report["detection_benchmarks"]["percentage_deviation"][
                "metrics"
            ]["false_positive_rate"],
            self.report["detection_metrics"]["metrics"][
                "false_positive_rate"
            ],
        )

    def test_reasoning_tool_and_reliability_evaluation(self):
        self.assertEqual(len(self.report["reasoning_scores"]), 11)
        self.assertTrue(all(
            score["passed"] for score in self.report["reasoning_scores"]
        ))
        self.assertEqual(
            self.report["tool_evaluation"]["total_cases"],
            10,
        )
        self.assertEqual(
            self.report["tool_evaluation"]["passed_cases"],
            10,
        )
        self.assertEqual(
            self.report["reliability_evaluation"]["total_cases"],
            13,
        )
        self.assertEqual(
            self.report["reliability_evaluation"]["passed_cases"],
            13,
        )
        self.assertEqual(self.report["data_validation"]["total_cases"], 2)
        self.assertEqual(self.report["data_validation"]["passed_cases"], 2)
        self.assertEqual(self.report["errors"], [])

    def test_report_generation_and_shape(self):
        self.assertTrue(self.report_path.is_file())
        with self.report_path.open(encoding="utf-8") as file:
            written = json.load(file)
        self.assertEqual(written["total_test_cases"], 50)
        self.assertIn("timestamp", written)
        self.assertIn("per_test_results", written)
        self.assertIn("detection_metrics", written)

    def test_invalid_evaluation_cases(self):
        with tempfile.TemporaryDirectory() as directory:
            invalid_path = Path(directory) / "invalid.json"
            invalid_path.write_text(
                json.dumps({"cases": [{"id": "missing-fields"}]}),
                encoding="utf-8",
            )
            with self.assertRaises(EvaluationDatasetError):
                load_golden_dataset(invalid_path)

        invalid_detection = {
            "id": "invalid-detection",
            "category": "detection",
            "input": {
                "metric": "revenue",
                "values": [100, 110],
                "ground_truth": [False],
            },
            "expected_anomalies": [],
        }
        with self.assertRaises(EvaluationDatasetError):
            _evaluate_detection_case(invalid_detection)


if __name__ == "__main__":
    unittest.main()
