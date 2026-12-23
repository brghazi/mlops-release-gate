import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.main import run_model  # noqa: E402

DATASET_PATH = ROOT / "eval" / "golden_dataset.jsonl"
REPORT_PATH = ROOT / "artifacts" / "gate_report.json"

MIN_ACCURACY = 0.75
MIN_AVG_CONFIDENCE = 0.70


def evaluate_version(version: str, rows: list[dict]) -> dict:
    correct = 0
    confidences = []
    failures = []

    for row in rows:
        pred_cat, conf = run_model(row["text"], version)
        confidences.append(conf)
        if pred_cat == row["expected_category"]:
            correct += 1
        else:
            failures.append(
                {
                    "id": row["id"],
                    "expected": row["expected_category"],
                    "predicted": pred_cat,
                }
            )

    total = len(rows)
    accuracy = round(correct / total, 4)
    avg_conf = round(sum(confidences) / total, 4)
    passed = accuracy >= MIN_ACCURACY and avg_conf >= MIN_AVG_CONFIDENCE
    return {
        "version": version,
        "total_cases": total,
        "correct": correct,
        "accuracy": accuracy,
        "avg_confidence": avg_conf,
        "thresholds": {
            "min_accuracy": MIN_ACCURACY,
            "min_avg_confidence": MIN_AVG_CONFIDENCE,
        },
        "passed": passed,
        "failures": failures,
    }


def main() -> int:
    target_version = sys.argv[1] if len(sys.argv) > 1 else "v1.1.0"
    rows = [
        json.loads(line)
        for line in DATASET_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) < 20:
        raise ValueError("Golden dataset must have at least 20 cases.")

    baseline_report = evaluate_version("v1.0.0", rows)
    target_report = evaluate_version(target_version, rows)

    output = {
        "baseline": baseline_report,
        "target": target_report,
    }
    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))

    return 0 if target_report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())