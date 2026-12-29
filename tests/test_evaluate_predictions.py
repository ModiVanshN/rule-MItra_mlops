"""Regression tests for offline prediction evaluation."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from src.evaluate_predictions import evaluate, read_predictions


class TestEvaluation(unittest.TestCase):
    def test_threshold_and_confusion(self):
        records = [
            {"expected": "greeting", "predicted": "greeting", "confidence": 0.9},
            {"expected": "goodbye", "predicted": "greeting", "confidence": 0.65},
            {"expected": "goodbye", "predicted": "goodbye", "confidence": 0.60},
            {"expected": "unknown", "predicted": "greeting", "confidence": 0.2},
        ]
        report = evaluate(records)
        self.assertEqual(report["total"], 4)
        self.assertAlmostEqual(report["accuracy"], 0.75)
        self.assertAlmostEqual(report["coverage"], 0.75)
        self.assertAlmostEqual(report["accepted_accuracy"], 2 / 3)
        self.assertAlmostEqual(report["macro_f1"], 7 / 9)
        self.assertEqual(report["confusion_matrix"]["goodbye"]["greeting"], 1)
        self.assertEqual(report["confusion_matrix"]["unknown"]["unknown"], 1)
        self.assertEqual(report["per_label"]["goodbye"]["support"], 2)

    def test_all_abstained(self):
        report = evaluate([{"expected": "hello", "predicted": "hello", "confidence": 0.1}])
        self.assertEqual(report["coverage"], 0)
        self.assertIsNone(report["accepted_accuracy"])
        self.assertEqual(report["abstained"], 1)

    def test_existing_unknown_not_recovered(self):
        report = evaluate([{"expected": "unknown", "predicted": "unknown", "confidence": 0.9}], 0)
        self.assertEqual(report["accuracy"], 1)
        self.assertEqual(report["coverage"], 0)

    def test_rejects_invalid_confidence(self):
        for confidence in (True, -0.1, 1.1, float("nan"), "0.8", None):
            with self.subTest(confidence=confidence):
                with self.assertRaises(ValueError):
                    evaluate([{"expected": "a", "predicted": "a", "confidence": confidence}])

    def test_rejects_invalid_threshold(self):
        for threshold in (-1, 2, float("inf"), True):
            with self.subTest(threshold=threshold):
                with self.assertRaises(ValueError):
                    evaluate([], threshold)

    def test_rejects_empty_records(self):
        with self.assertRaises(ValueError):
            evaluate([])

    def test_rejects_invalid_label(self):
        with self.assertRaisesRegex(ValueError, "expected"):
            evaluate([{"expected": " ", "predicted": "a", "confidence": 0.8}])

    def test_jsonl_reader_and_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Path(tmp) / "predictions.jsonl"
            output = Path(tmp) / "report.json"
            fixture.write_text(
                '{"expected":"hello","predicted":"hello","confidence":0.7}\n\n',
                encoding="utf-8",
            )
            self.assertEqual(len(read_predictions(fixture)), 1)
            result = subprocess.run(
                [sys.executable, "-m", "src.evaluate_predictions", str(fixture),
                 "--threshold", "0.8", "--output", str(output)],
                capture_output=True, text=True, check=True,
            )
            self.assertEqual(result.stdout, "")
            self.assertEqual(json.loads(output.read_text())["abstained"], 1)

    def test_invalid_json_has_line_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Path(tmp) / "bad.jsonl"
            fixture.write_text("\n{invalid}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Line 2"):
                read_predictions(fixture)

    def test_cli_fails_on_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(
                [sys.executable, "-m", "src.evaluate_predictions", str(Path(tmp) / "missing")],
                capture_output=True, text=True,
            )
        self.assertEqual(result.returncode, 2)
        self.assertIn("Error:", result.stderr)


if __name__ == "__main__":
    unittest.main()
