import json
import sys
import time
import uuid
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.main import run_model  # noqa: E402

LOG_PATH = ROOT / "monitoring" / "logs.jsonl"
SUMMARY_PATH = ROOT / "artifacts" / "monitoring_summary.json"

MAX_ERROR_RATE = 0.05
MAX_P95_MS = 25.0
MAX_LENGTH_DRIFT_RATIO = 1.6


def simulate_batch(version: str, texts: list[str], inject_errors: int = 0) -> list[dict]:
    records = []
    for idx, text in enumerate(texts):
        request_id = str(uuid.uuid4())
        start = time.perf_counter()
        try:
            if idx < inject_errors:
                raise RuntimeError("Simulated upstream timeout")
            if len(text.strip()) < 3:
                raise ValueError("Invalid short payload")
            category, confidence = run_model(text, version)
            status = 200
            error = None
        except Exception as exc:
            category, confidence = "error", 0.0
            status = 500 if isinstance(exc, RuntimeError) else 422
            error = str(exc)

        latency_ms = round((time.perf_counter() - start) * 1000, 3)
        records.append(
            {
                "request_id": request_id,
                "version": version,
                "status": status,
                "latency_ms": latency_ms,
                "text_len": len(text),
                "category": category,
                "confidence": confidence,
                "error": error,
            }
        )
    return records


def main() -> None:
    baseline_texts = [
        "Refund my order please",
        "Double charged on card",
        "Driver is late",
        "Missing fries in bag",
        "Need invoice copy",
        "Where is rider",
        "App logged me out",
        "Charged twice",
        "Late ETA update",
        "Change phone number",
    ] * 2  # 20 baseline requests

    shifted_texts = [
        "URGENT CRYPTO WALLET DRAINED ON SOLANA BRIDGE SEND SEED RECOVERY NOW " * 2,
        "x",
        "ORDER_ID_999999_RAW_JSON_DUMP_NO_INTENT_PAYLOAD_STREAM_BUFFER_OVERFLOW " * 2,
        "aa",
        "PROMO_CODE_EXPLOIT_SQL_INJECTION_TEST_STRING_FOR_GATEWAY_CHECK " * 2,
        "late",
        "MULTI_TENANT_WEBHOOK_RETRY_STORM_WITH_EMPTY_HEADERS_AND_LONG_BODY " * 2,
        "?",
        "UNSTRUCTURED_TELEMETRY_BLOB_1234567890_ABCDEFGHIJKLMNOPQRSTUVWX " * 2,
        "ok",
        "RAW_EXPORT_ROW_WITH_EXCESSIVE_PADDING_FOR_DRIFT_DETECTION_TEST " * 2,
        "refund",
        "CALLBACK_TIMEOUT_TRACE_ID_88123_PAYLOAD_TOO_VERBOSE_FOR_TRIAGE " * 2,
        "no",
        "SYNTHETIC_LOAD_GENERATOR_BURST_TEXT_EXCEEDING_NORMAL_LENGTH " * 2,
    ]  # 15 shifted/noisy requests -> 35 total

    records = simulate_batch("v1.0.0", baseline_texts, inject_errors=0)
    records.extend(simulate_batch("v1.1.0", shifted_texts, inject_errors=2))

    LOG_PATH.parent.mkdir(exist_ok=True)
    with LOG_PATH.open("w", encoding="utf-8") as fh:
        for row in records:
            fh.write(json.dumps(row) + "\n")

    latencies = np.array([r["latency_ms"] for r in records], dtype=float)
    errors = sum(1 for r in records if r["status"] >= 400)
    error_rate = round(errors / len(records), 4)
    p95_latency_ms = round(float(np.percentile(latencies, 95)), 3)

    ref_lengths = np.array([r["text_len"] for r in records[:20]], dtype=float)
    cur_lengths = np.array([r["text_len"] for r in records[20:]], dtype=float)
    drift_ratio = round(float(cur_lengths.mean() / max(ref_lengths.mean(), 1.0)), 3)

    alerts = []
    if error_rate > MAX_ERROR_RATE:
        alerts.append(f"HIGH_ERROR_RATE: {error_rate:.2%} > {MAX_ERROR_RATE:.2%}")
    if p95_latency_ms > MAX_P95_MS:
        alerts.append(f"HIGH_P95_LATENCY: {p95_latency_ms}ms > {MAX_P95_MS}ms")
    if drift_ratio > MAX_LENGTH_DRIFT_RATIO:
        alerts.append(f"INPUT_LENGTH_DRIFT: ratio {drift_ratio} > {MAX_LENGTH_DRIFT_RATIO}")

    summary = {
        "total_requests": len(records),
        "error_count": errors,
        "error_rate": error_rate,
        "p95_latency_ms": p95_latency_ms,
        "ref_avg_text_len": round(float(ref_lengths.mean()), 2),
        "cur_avg_text_len": round(float(cur_lengths.mean()), 2),
        "drift_ratio": drift_ratio,
        "alerts_triggered": alerts,
    }
    SUMMARY_PATH.parent.mkdir(exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()