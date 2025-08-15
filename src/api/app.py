from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response
import joblib
from pathlib import Path
import os
import time
import csv

LABELS = ["negative", "neutral", "positive"]
LABEL_TO_ID = {name: i for i, name in enumerate(LABELS)}

PRED_COUNTER = Counter("sentiment_predictions_total", "Total number of predictions", ["label"])
LATENCY = Histogram("sentiment_inference_latency_seconds", "Inference latency in seconds")
HEALTH_GAUGE = Gauge("sentiment_service_health", "Service health status (1=up)")
FEEDBACK_COUNTER = Counter("sentiment_feedback_total", "Total number of feedback items", ["label"])

class PredictIn(BaseModel):
    text: str

class PredictOut(BaseModel):
    label: str
    proba: float | None = None

class FeedbackIn(BaseModel):
    text: str
    label: str | None = None
    label_id: int | None = None

app = FastAPI(title="Sentiment API")

model = None

@app.on_event("startup")
def load_model():
    global model
    model_path = os.getenv("MODEL_PATH", "artifacts/model.joblib")
    p = Path(model_path)
    if not p.exists():
        raise RuntimeError(f"Model not found at {p}")
    model = joblib.load(p)
    HEALTH_GAUGE.set(1)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictOut)
def predict(inp: PredictIn):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    start = time.time()
    pred = model.predict([inp.text])[0]
    proba = None
    if hasattr(model, "predict_proba"):
        p = model.predict_proba([inp.text])[0]
        proba = float(max(p))
    LATENCY.observe(time.time() - start)
    label = LABELS[int(pred)] if isinstance(pred, (int, float)) else str(pred)
    PRED_COUNTER.labels(label=label).inc()
    return {"label": label, "proba": proba}

@app.post("/feedback")
def feedback(inp: FeedbackIn):
    # Determine label_id
    if inp.label_id is not None:
        lid = int(inp.label_id)
        if lid not in (0, 1, 2):
            raise HTTPException(status_code=400, detail="label_id must be 0,1,2")
        label_name = LABELS[lid]
    elif inp.label is not None:
        if inp.label not in LABEL_TO_ID:
            raise HTTPException(status_code=400, detail=f"label must be one of {list(LABEL_TO_ID.keys())}")
        lid = LABEL_TO_ID[inp.label]
        label_name = inp.label
    else:
        raise HTTPException(status_code=400, detail="Provide label or label_id")

    feedback_path = Path(os.getenv("FEEDBACK_PATH", "data/feedback.csv"))
    feedback_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = feedback_path.exists()

    with feedback_path.open("a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["text", "label_id"])  # header
        writer.writerow([inp.text, lid])
    FEEDBACK_COUNTER.labels(label=label_name).inc()
    return {"status": "ok", "label_id": lid, "label": label_name}

@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
