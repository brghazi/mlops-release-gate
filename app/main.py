import time
import uuid
from fastapi import FastAPI, HTTPException
from app.schemas import PredictRequest, PredictResponse

app = FastAPI(title="Support Triage Service", version="1.0.0")

def run_model(text: str, version: str) -> tuple[str, float]:
    lower = text.lower()
    if version == "v1.0.0":
        if any(k in lower for k in ("refund", "charged", "charge", "invoice", "payment", "receipt", "promo")):
            return "billing", 0.85
        if any(k in lower for k in ("driver", "rider", "late", "delivery", "delivered")):
            return "delivery", 0.84
        return "general", 0.72
    if version == "v1.1.0":
        # Candidate: slightly sharper routing, intentionally flawed on "missing item" for gate demo
        if "refund" in lower or "double charge" in lower:
            return "billing", 0.91
        if "late" in lower or "driver" in lower:
            return "delivery", 0.88
        return "general", 0.70
    raise ValueError(f"Unsupported version: {version}")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    start = time.perf_counter()
    request_id = str(uuid.uuid4())
    try:
        category, confidence = run_model(req.text, req.version)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    return PredictResponse(
        request_id=request_id,
        version=req.version,
        category=category,
        confidence=confidence,
        latency_ms=latency_ms,
    )