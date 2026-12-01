import unittest

from src.evaluation.metrics import (
    calculate_accuracy,
    calculate_detection_metrics,
    calculate_f1,
    calculate_false_positive_rate,
    calculate_precision,
    calculate_recall,
    calculate_specificity,
)


class EvaluationMetricsTests(unittest.TestCase):
    def test_confusion_matrix_metrics(self):
        self.assertEqual(calculate_precision(3, 1), 0.75)
        self.assertEqual(calculate_recall(3, 1), 0.75)
        self.assertEqual(calculate_f1(3, 1, 1), 0.75)
        self.assertEqual(calculate_accuracy(3, 5, 1, 1), 0.8)
        self.assertEqual(calculate_specificity(5, 1), 5 / 6)
        self.assertEqual(calculate_false_positive_rate(5, 1), 1 / 6)

    def test_zero_denominators_are_unavailable(self):
        result = calculate_detection_metrics([], [])
        self.assertIsNone(result["metrics"]["precision"])
        self.assertIsNone(result["metrics"]["recall"])
        self.assertIsNone(result["metrics"]["f1"])
        self.assertIsNone(result["metrics"]["accuracy"])
        self.assertIsNone(result["metrics"]["specificity"])
        self.assertIsNone(result["metrics"]["false_positive_rate"])
        self.assertIn("specificity", result["undefined_reasons"])

    def test_unavailable_ground_truth_is_explicit(self):
        result = calculate_detection_metrics(None, [False])
        self.assertIsNone(result["confusion_matrix"])
        self.assertIn("Ground-truth", result["unavailable_reason"])


if __name__ == "__main__":
    unittest.main()
