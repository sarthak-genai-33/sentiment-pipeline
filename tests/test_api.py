import os
import tempfile
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.train import build_pipeline
import joblib


def make_temp_model(tmp_path: Path) -> Path:
    # Build a tiny model from the sample CSV
    from pandas import read_csv
    df = read_csv("data/raw/sample_reviews.csv")
    pipe = build_pipeline()
    pipe.fit(df["text"], df["label"].map({"negative":0,"neutral":1,"positive":2}))
    model_path = tmp_path / "model.joblib"
    joblib.dump(pipe, model_path)
    return model_path


def test_health_predict_and_feedback(monkeypatch, tmp_path):
    model_path = make_temp_model(tmp_path)
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    feedback_file = tmp_path / "feedback.csv"
    monkeypatch.setenv("FEEDBACK_PATH", str(feedback_file))

    from src.api.app import app  # import after env set
    client = TestClient(app)

    # health
    res = client.get('/health')
    assert res.status_code == 200

    # predict
    res = client.post('/predict', json={"text": "I love it"})
    assert res.status_code == 200
    body = res.json()
    assert body["label"] in ["negative","neutral","positive"]

    # feedback by label
    res = client.post('/feedback', json={"text": "I love it", "label": "positive"})
    assert res.status_code == 200
    # feedback by label_id
    res = client.post('/feedback', json={"text": "Not good", "label_id": 0})
    assert res.status_code == 200

    # feedback file created with header
    content = Path(feedback_file).read_text().strip().splitlines()
    assert content[0] == "text,label_id"
    assert len(content) >= 3
