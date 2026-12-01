import unittest

from src.evaluation.scorecard import (
    DEFAULT_DIMENSION_WEIGHTS,
    build_quality_scorecard,
)


def _complete_report():
    return {
        "total_cases": 20,
        "passed_cases": 20,
        "detection_benchmarks": {
            "hybrid": {"metrics": {"f1": 0.9}},
        },
        "reasoning_scores": [{"percentage": 80.0}],
        "tool_evaluation": {
            "cases": [{"percentage": 90.0}],
        },
        "reliability_evaluation": {
            "cases": [{"percentage": 100.0}],
        },
        "per_test_results": [],
    }


class EvaluationScorecardTests(unittest.TestCase):
    def test_weighted_score_and_transparent_weights(self):
        scorecard = build_quality_scorecard(_complete_report())
        expected = (
            90 * DEFAULT_DIMENSION_WEIGHTS["detection"]
            + 80 * DEFAULT_DIMENSION_WEIGHTS["reasoning"]
            + 90 * DEFAULT_DIMENSION_WEIGHTS["tool_use"]
            + 100 * DEFAULT_DIMENSION_WEIGHTS["reliability"]
        )
        self.assertEqual(scorecard["overall_score"], expected)
        self.assertEqual(
            scorecard["effective_weights"],
            {
                "detection": 0.4,
                "reasoning": 0.25,
                "tool_use": 0.2,
                "reliability": 0.15,
            },
        )
        self.assertEqual(scorecard["quality_status"], "Good")

    def test_missing_dimensions_are_renormalized_and_reported(self):
        report = {
            "total_cases": 1,
            "passed_cases": 1,
            "per_test_results": [],
        }
        scorecard = build_quality_scorecard(report)
        self.assertIsNone(scorecard["overall_score"])
        self.assertEqual(scorecard["evaluation_coverage"]["coverage_percent"], 0)
        self.assertTrue(scorecard["warnings"])

    def test_critical_failure_overrides_high_aggregate(self):
        report = _complete_report()
        report["per_test_results"] = [{
            "test_id": "critical-tool-allowlist",
            "critical": True,
            "passed": False,
        }]
        scorecard = build_quality_scorecard(report)
        self.assertEqual(scorecard["quality_status"], "Critical")
        self.assertEqual(
            scorecard["failed_critical_tests"],
            ["critical-tool-allowlist"],
        )

    def test_invalid_weights_are_rejected(self):
        with self.assertRaises(ValueError):
            build_quality_scorecard(
                _complete_report(),
                {"detection": 0, "reasoning": 0, "tool_use": 0, "reliability": 0},
            )


if __name__ == "__main__":
    unittest.main()
