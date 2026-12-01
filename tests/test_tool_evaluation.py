import unittest

from src.evaluation.dataset_loader import (
    DEFAULT_DATASET_PATH,
    cases_for_category,
    load_golden_dataset,
)
from src.evaluation.scoring import score_tool_behavior
from src.evaluation.tool_evaluator import evaluate_tool_case


class ToolEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dataset = load_golden_dataset(DEFAULT_DATASET_PATH)
        ids = [
            case["id"]
            for case in dataset["cases"]
            if case["category"] == "tool"
        ]
        cls.cases = cases_for_category(dataset, ids)

    def test_tool_cases_use_mocked_central_dispatcher(self):
        results = [evaluate_tool_case(case) for case in self.cases]
        self.assertTrue(all(result["passed"] for result in results))
        self.assertEqual(len(results), 10)

    def test_multiple_tool_calls_are_ordered_and_dispatched(self):
        case = next(
            case for case in self.cases
            if case["id"] == "tool-multiple-tools"
        )
        result = evaluate_tool_case(case)
        self.assertEqual(
            [call["name"] for call in result["observed"]["dispatcher_calls"]],
            ["get_anomaly_history", "get_active_alerts"],
        )
        self.assertEqual(len(result["observed"]["dispatcher_results"]), 2)

    def test_wrong_tool_selection_fails(self):
        result = score_tool_behavior(
            "wrong-tool",
            {
                "tool_calls": [{
                    "name": "get_active_alerts",
                    "arguments": {},
                }],
                "dispatcher_called": False,
                "tool_error": False,
            },
            {
                "tool_calls": [{
                    "name": "get_metric_summary",
                    "arguments": {"metric": "revenue"},
                }],
                "dispatcher_called": False,
                "dispatcher_calls": [],
                "tool_error": False,
            },
            {
                "correct_tool": 1,
                "correct_arguments": 1,
                "dispatcher_behavior": 1,
                "controlled_error": 1,
            },
        )
        self.assertFalse(result["passed"])
        self.assertFalse(
            result["criterion_scores"]["correct_tool"]["passed"]
        )


if __name__ == "__main__":
    unittest.main()
