import unittest

from src.evaluation.dataset_loader import (
    DEFAULT_DATASET_PATH,
    cases_for_category,
    load_golden_dataset,
)
from src.evaluation.reasoning_evaluator import evaluate_reasoning_case
from src.evaluation.scoring import score_reasoning_case


class ReasoningEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dataset = load_golden_dataset(DEFAULT_DATASET_PATH)
        ids = [
            case["id"]
            for case in dataset["cases"]
            if case["category"] == "reasoning"
        ]
        cls.cases = cases_for_category(dataset, ids)

    def test_business_reasoning_scenarios_use_existing_rules(self):
        results = [evaluate_reasoning_case(case) for case in self.cases]
        self.assertTrue(all(result["passed"] for result in results))
        self.assertTrue(all(
            result["score"]["evaluation_method"] == "deterministic_rubric"
            for result in results
        ))

    def test_partial_criterion_score_is_one(self):
        result = score_reasoning_case(
            "partial",
            [{
                "pattern": "Expected A",
                "observation": "Revenue fell.",
                "hypothesis": "This may be related.",
                "recommendation": "Review pricing.",
            }],
            {
                "expected_patterns": ["Expected A", "Expected B"],
                "required_related_metrics": ["revenue", "traffic"],
                "metric_terms": {
                    "revenue": ["revenue"],
                    "traffic": ["traffic"],
                },
                "evidence_terms": ["revenue fell", "traffic was stable"],
                "cautious_hypothesis_terms": ["may"],
                "unsupported_claim_terms": ["proves"],
                "recommendation_terms": ["review pricing"],
            },
        )
        self.assertEqual(
            result["criterion_scores"][
                "primary_anomaly_identification"
            ]["score"],
            1,
        )
        self.assertEqual(
            result["criterion_scores"]["related_metric_use"]["score"],
            1,
        )

    def test_invalid_rubric_is_rejected(self):
        with self.assertRaises(ValueError):
            score_reasoning_case(
                "invalid",
                [],
                {"expected_patterns": []},
                rubric={"unsupported_criterion": 2},
            )


if __name__ == "__main__":
    unittest.main()
