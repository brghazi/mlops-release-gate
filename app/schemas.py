from pydantic import BaseModel, Field

class PredictRequest(BaseModel):
    ticket_id: str = Field(..., min_length=1)
    text: str = Field(..., min_length=3, max_length=2000)
    version: str = Field(default="v1.0.0", pattern=r"^v\d+\.\d+\.\d+$")

class PredictResponse(BaseModel):
    request_id: str
    version: str
    category: str
    confidence: float
    latency_ms: float