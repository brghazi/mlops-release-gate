# Release Notes

## v1.0.0 (Known-Good Baseline)
- FastAPI service with `/health` and `/predict`, Pydantic validation, `request_id`, and latency tracking.
- MLflow SQLite tracking (`module9-support-triage`) with run summaries under `artifacts/`.
- Active rollback target after `v1.1.0-rc1` was blocked.

## v1.1.0-rc1 (Blocked Candidate)
- Failed release gate (`exit code 1`) with `0.7083` accuracy vs `0.75` threshold.
- Monitoring simulation (35 requests) triggered `HIGH_ERROR_RATE` (17.14%) and `INPUT_LENGTH_DRIFT` (4.069x).