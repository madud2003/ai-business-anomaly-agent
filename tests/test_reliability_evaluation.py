import unittest

from src.evaluation.dataset_loader import (
    DEFAULT_DATASET_PATH,
    cases_for_category,
    load_golden_dataset,
)
from src.evaluation.reliability_evaluator import (
    evaluate_reliability_case,
)


class ReliabilityEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dataset = load_golden_dataset(DEFAULT_DATASET_PATH)
        ids = [
            case["id"]
            for case in dataset["cases"]
            if case["category"] == "reliability"
        ]
        cls.cases = cases_for_category(dataset, ids)

    def test_all_reliability_fixtures_are_offline_and_pass(self):
        results = [evaluate_reliability_case(case) for case in self.cases]
        self.assertEqual(len(results), 13)
        self.assertTrue(all(result["passed"] for result in results))

    def test_recovery_and_cooldown_are_reported(self):
        results = {
            case["id"]: evaluate_reliability_case(case)
            for case in self.cases
        }
        self.assertEqual(
            results["reliability-provider-recovery"]["observed"][
                "recovered_providers"
            ],
            ["recovering"],
        )
        self.assertEqual(
            results["reliability-cooldown"]["observed"][
                "cooldown_providers"
            ],
            ["cooling"],
        )


if __name__ == "__main__":
    unittest.main()
