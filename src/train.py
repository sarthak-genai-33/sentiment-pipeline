import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

LABELS = {"negative": 0, "neutral": 1, "positive": 2}
INV_LABELS = {v: k for k, v in LABELS.items()}


def load_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # Expect columns: text, label (string in {negative, neutral, positive})
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("Input CSV must have columns: text,label")
    df = df.dropna(subset=["text", "label"]).copy()
    df["label_id"] = df["label"].map(LABELS)
    if df["label_id"].isna().any():
        bad = df[df["label_id"].isna()]["label"].unique()
        raise ValueError(f"Unknown labels found: {bad}")
    return df


def build_pipeline(max_features: int = 20000) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=max_features, ngram_range=(1,2)) ),
        ("clf", LogisticRegression(max_iter=1000, n_jobs=1))
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--test_size", type=float, default=0.2)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(Path(args.input))
    X_train, X_test, y_train, y_test = train_test_split(df["text"], df["label_id"], test_size=args.test_size, random_state=42, stratify=df["label_id"])

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True, target_names=["negative","neutral","positive"]) 

    model_path = output_dir / "model.joblib"
    joblib.dump(pipe, model_path)

    meta = {
        "labels": LABELS,
        "accuracy": acc,
        "report": report
    }
    (output_dir / "metrics.json").write_text(json.dumps(meta, indent=2))

    print(json.dumps({"model_path": str(model_path), "accuracy": acc}, indent=2))


if __name__ == "__main__":
    main()
