# Sentiment Analysis Pipeline

End-to-end NLP pipeline to classify customer reviews as positive, negative, or neutral.

Components:
- Data ingestion (Twitter, Amazon reviews, generic streaming)
- Training pipeline (TF-IDF + Logistic Regression baseline)
- Inference API (FastAPI) with Prometheus metrics and feedback endpoint (POST /feedback to persist labeled data)
- Drift detection + automated retraining trigger
- Docker images for trainer and API
- Kubernetes manifests with monitoring (Prometheus + Grafana)
- CI/CD via GitHub Actions

## Quickstart

1) Setup environment
- Python 3.10+
- Docker
- kubectl + a Kubernetes cluster (kind/minikube/your cloud)
- GitHub Actions for CI/CD (optional)

2) Install deps
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

3) Train locally
```
python src/train.py --input data/raw/sample_reviews.csv --output_dir artifacts
```

4) Run API locally
```
uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload
```

5) Docker build
```
docker build -f docker/Dockerfile.api -t sentiment-api:local .
docker build -f docker/Dockerfile.train -t sentiment-train:local .
```

6) Kubernetes deploy (example)
```
kubectl apply -f k8s/namespace.yaml
kubectl -n sentiment apply -f k8s/configmap.yaml -f k8s/deployment.yaml -f k8s/service.yaml -f k8s/hpa.yaml -f k8s/servicemonitor.yaml
kubectl -n sentiment apply -f k8s/cronjob-drift.yaml
```

See docs in each directory for more details.
