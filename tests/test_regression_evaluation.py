import json
from pathlib import Path
import tempfile
import unittest

from src.evaluation.regression_evaluator import (
    compare_reports,
    load_baseline,
    save_baseline,
)


def _report(
    *,
    detection_f1=0.9,
    false_positive_rate=0.1,
    reasoning=90.0,
    tool=90.0,
    reliability_passed=10,
    critical_failure=False,
):
    return {
        "run_id": "test-run",
        "dataset_version": "1",
        "detection_benchmarks": {
            "hybrid": {
                "metrics": {
                    "precision": 0.9,
                    "recall": 0.9,
                    "f1": detection_f1,
                    "accuracy": 0.9,
                    "specificity": 1 - false_positive_rate,
                    "false_positive_rate": false_positive_rate,
                },
            },
        },
        "reasoning_evaluation": {
            "average_score_percent": reasoning,
        },
        "tool_evaluation": {
            "average_score_percent": tool,
        },
        "reliability_evaluation": {
            "total_cases": 10,
            "passed_cases": reliability_passed,
        },
        "total_test_cases": 20,
        "passed_cases": 20,
        "per_test_results": [{
            "test_id": "critical-case",
            "critical": critical_failure,
            "passed": not critical_failure,
        }],
    }


class RegressionEvaluationTests(unittest.TestCase):
    def test_no_regression_and_improvement(self):
        baseline = _report()
        self.assertEqual(
            compare_reports(_report(), baseline)["status"],
            "no_regression",
        )
        improved = _report(detection_f1=0.95)
        self.assertEqual(
            compare_reports(improved, baseline)["status"],
            "improved",
        )

    def test_detection_and_critical_regressions_are_reported(self):
        result = compare_reports(
            _report(detection_f1=0.8, critical_failure=True),
            _report(),
        )
        self.assertEqual(result["status"], "regression")
        failed_metrics = {
            item["metric"] for item in result["failed_checks"]
        }
        self.assertIn("detection_f1", failed_metrics)
        self.assertIn("critical_cases", failed_metrics)

    def test_false_positive_rate_increase_is_a_regression(self):
        result = compare_reports(
            _report(false_positive_rate=0.2),
            _report(false_positive_rate=0.1),
        )
        self.assertEqual(result["status"], "regression")
        self.assertIn(
            "detection_false_positive_rate",
            {item["metric"] for item in result["failed_checks"]},
        )

    def test_missing_baseline_is_handled_gracefully(self):
        result = compare_reports(_report(), None)
        self.assertEqual(result["status"], "not_compared")
        self.assertTrue(result["warnings"])

    def test_baseline_requires_explicit_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "baseline.json"
            save_baseline(_report(), path)
            self.assertIsNotNone(load_baseline(path))
            with self.assertRaises(FileExistsError):
                save_baseline(_report(), path)
            save_baseline(_report(detection_f1=0.95), path, overwrite=True)

            invalid = Path(directory) / "invalid.json"
            invalid.write_text(json.dumps({"not_metrics": {}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_baseline(invalid)


if __name__ == "__main__":
    unittest.main()
