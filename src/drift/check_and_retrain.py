import os
import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score
from datetime import datetime
import subprocess

THRESHOLD = float(os.getenv("ACCURACY_THRESHOLD", "0.80"))
ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", "artifacts"))
FEEDBACK_CSV = Path(os.getenv("FEEDBACK_CSV", "data/feedback.csv"))
TRAIN_INPUT = Path(os.getenv("TRAIN_INPUT", "data/raw/sample_reviews.csv"))


def load_model():
    model_path = ARTIFACT_DIR / "model.joblib"
    if not model_path.exists():
        return None
    return joblib.load(model_path)


def compute_accuracy_on_feedback(model) -> float | None:
    if not FEEDBACK_CSV.exists():
        return None
    df = pd.read_csv(FEEDBACK_CSV)
    if df.empty:
        return None
    y_true = df["label_id"]
    y_pred = model.predict(df["text"])
    return float(accuracy_score(y_true, y_pred))


def retrain():
    cmd = ["python", "src/train.py", "--input", str(TRAIN_INPUT), "--output_dir", str(ARTIFACT_DIR)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Retrain failed: {res.stderr}")
    return res.stdout


def main():
    model = load_model()
    if model is None:
        print("No model found; triggering initial training")
        out = retrain()
        print(out)
        return

    acc = compute_accuracy_on_feedback(model)
    print(json.dumps({"feedback_accuracy": acc, "threshold": THRESHOLD}))
    if acc is not None and acc < THRESHOLD:
        print(f"Accuracy {acc:.3f} below threshold {THRESHOLD}; retraining...")
        out = retrain()
        (ARTIFACT_DIR / "retrain_log.txt").write_text(f"{datetime.utcnow().isoformat()}\n{out}\n")


if __name__ == "__main__":
    main()
