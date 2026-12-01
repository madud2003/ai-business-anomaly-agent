import json
from pathlib import Path
import tempfile
import unittest

from src.evaluation.evaluator import run_evaluation
from src.evaluation.report_generator import (
    load_history,
    load_report,
)


class EvaluationReportTests(unittest.TestCase):
    def test_json_summary_and_history_are_written(self):
        with tempfile.TemporaryDirectory() as directory:
            legacy_path = Path(directory) / "evaluation.json"
            report = run_evaluation(report_path=legacy_path)
            json_path = Path(report["report_paths"]["json"])
            summary_path = Path(report["report_paths"]["summary"])

            loaded = load_report(json_path)
            history = load_history(json_path.parent)
            summary = summary_path.read_text(encoding="utf-8")
            self.assertEqual(loaded["run_id"], report["run_id"])
            self.assertEqual(len(history), 1)
            self.assertIn("Detection benchmark", summary)
            self.assertTrue(legacy_path.is_file())

    def test_invalid_report_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            path.write_text(json.dumps({"wrong": True}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_report(path)


if __name__ == "__main__":
    unittest.main()
