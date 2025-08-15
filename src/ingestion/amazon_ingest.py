import os
import time
import json
from pathlib import Path
import httpx

# Placeholder: mock Amazon reviews ingestion via public sample endpoint or your proxy.
# Provide AMAZON_REVIEWS_URL env var that returns JSON with fields: reviewText, overall


def main():
    url = os.getenv("AMAZON_REVIEWS_URL")
    out_dir = Path(os.getenv("OUT_DIR", "data/raw/amazon"))
    out_dir.mkdir(parents=True, exist_ok=True)

    if not url:
        raise SystemExit("AMAZON_REVIEWS_URL not set")

    with httpx.Client(timeout=30.0) as client:
        r = client.get(url)
        r.raise_for_status()
        data = r.json()

    ts = int(time.time())
    (out_dir / f"reviews_{ts}.json").write_text(json.dumps(data, indent=2))
    print(f"Wrote {out_dir}")

if __name__ == "__main__":
    main()
