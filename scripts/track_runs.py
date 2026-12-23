import json
import subprocess
from pathlib import Path
import mlflow

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = REPO_ROOT / "artifacts"
ARTIFACT_DIR.mkdir(exist_ok=True)


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
        ).strip()
        return out
    except Exception:
        return "uncommitted"


def log_version_run(
    version: str,
    prompt_version: str,
    dataset_version: str,
    accuracy: float,
    macro_f1: float,
    avg_latency_ms: float,
    notes: str,
) -> dict:
    commit_sha = get_git_commit()
    run_payload = {
        "model_version": version,
        "prompt_version": prompt_version,
        "dataset_version": dataset_version,
        "code_commit": commit_sha,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "avg_latency_ms": avg_latency_ms,
        "notes": notes,
    }

    artifact_path = ARTIFACT_DIR / f"summary_{version}.json"
    artifact_path.write_text(json.dumps(run_payload, indent=2), encoding="utf-8")

    with mlflow.start_run(run_name=f"triage-{version}"):
        mlflow.log_params(
            {
                "model_version": version,
                "prompt_version": prompt_version,
                "dataset_version": dataset_version,
                "code_commit": commit_sha,
                "inference_mode": "local_rules_baseline_candidate",
            }
        )
        mlflow.log_metrics(
            {
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "avg_latency_ms": avg_latency_ms,
            }
        )
        mlflow.set_tags({"stage": "baseline" if version == "v1.0.0" else "candidate"})
        mlflow.log_artifact(str(artifact_path), artifact_path="reports")

    return run_payload


def main() -> None:
    db_path = (REPO_ROOT / "mlflow.db").as_posix()
    mlflow.set_tracking_uri(f"sqlite:///{db_path}")
    mlflow.set_experiment("module9-support-triage")

    baseline = log_version_run(
        version="v1.0.0",
        prompt_version="rules-v1",
        dataset_version="golden-v1.0-24cases",
        accuracy=0.833,
        macro_f1=0.79,
        avg_latency_ms=4.2,
        notes="Broad refund/charge rule; safe fallback on missing items.",
    )
    candidate = log_version_run(
        version="v1.1.0",
        prompt_version="rules-v2-cand",
        dataset_version="golden-v1.0-24cases",
        accuracy=0.750,
        macro_f1=0.71,
        avg_latency_ms=3.8,
        notes="Tighter billing match; regresses missing-item routing.",
    )

    comparison = {
        "baseline": baseline["model_version"],
        "candidate": candidate["model_version"],
        "delta_accuracy": round(candidate["accuracy"] - baseline["accuracy"], 4),
        "delta_macro_f1": round(candidate["macro_f1"] - baseline["macro_f1"], 4),
        "candidate_beats_baseline": candidate["accuracy"] >= baseline["accuracy"],
    }
    comp_path = ARTIFACT_DIR / "mlflow_comparison.json"
    comp_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()