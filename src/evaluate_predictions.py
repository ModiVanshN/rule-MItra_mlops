"""Evaluate held-out intent predictions from JSON Lines without ML dependencies."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path


UNKNOWN = "unknown"


def _validate_record(record, line_number):
    if not isinstance(record, dict):
        raise ValueError(f"Line {line_number}: expected a JSON object")
    for field in ("expected", "predicted"):
        value = record.get(field)
        if not isinstance(value, str) or not value.strip() or value != value.strip():
            raise ValueError(f"Line {line_number}: {field} must be a nonempty trimmed string")
    confidence = record.get("confidence")
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not math.isfinite(confidence)
        or not 0 <= confidence <= 1
    ):
        raise ValueError(f"Line {line_number}: confidence must be a finite number in [0, 1]")
    return record


def read_predictions(path):
    """Read JSONL predictions; blank lines are ignored."""
    records = []
    with open(path, encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Line {line_number}: invalid JSON: {exc.msg}") from exc
            records.append(_validate_record(record, line_number))
    if not records:
        raise ValueError("Prediction file must contain at least one record")
    return records


def evaluate(records, threshold=0.60):
    """Report accuracy, macro F1, coverage and accepted accuracy at a threshold.

    A raw predicted label with confidence below threshold is replaced by
    'unknown'. Already-abstained predictions cannot be recovered.
    """
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError("Threshold must be a finite number in [0, 1]")
    confusion = Counter()
    accepted = correct = accepted_correct = total = 0
    for index, record in enumerate(records, start=1):
        record = _validate_record(record, index)
        expected = record["expected"]
        predicted = (
            record["predicted"] if record["confidence"] >= threshold else UNKNOWN
        )
        confusion[(expected, predicted)] += 1
        total += 1
        correct += expected == predicted
        if predicted != UNKNOWN:
            accepted += 1
            accepted_correct += expected == predicted
    if not total:
        raise ValueError("At least one prediction is required")

    labels = sorted({label for pair in confusion for label in pair})
    per_label = {}
    for label in labels:
        tp = confusion[(label, label)]
        support = sum(confusion[(label, p)] for p in labels)
        predicted_count = sum(confusion[(e, label)] for e in labels)
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    return {
        "threshold": threshold,
        "total": total,
        "accuracy": correct / total,
        "macro_f1": sum(m["f1"] for m in per_label.values()) / len(labels),
        "coverage": accepted / total,
        "accepted_accuracy": accepted_correct / accepted if accepted else None,
        "abstained": total - accepted,
        "per_label": per_label,
        "confusion_matrix": {
            e: {p: confusion[(e, p)] for p in labels} for e in labels
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="JSONL file containing held-out predictions")
    parser.add_argument("--threshold", type=float, default=0.60)
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args(argv)
    try:
        report = evaluate(read_predictions(args.predictions), args.threshold)
        rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(rendered, encoding="utf-8")
        else:
            print(rendered, end="")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
