import os
import time
import json
from pathlib import Path
import httpx

# Simple polling of Twitter API v2 recent search endpoint
# Requires BEARER_TOKEN in env and QUERY

API_URL = "https://api.twitter.com/2/tweets/search/recent"


def main():
    bearer = os.getenv("TWITTER_BEARER_TOKEN")
    query = os.getenv("QUERY", "product review lang:en -is:retweet")
    out_dir = Path(os.getenv("OUT_DIR", "data/raw/twitter"))
    out_dir.mkdir(parents=True, exist_ok=True)

    if not bearer:
        raise SystemExit("TWITTER_BEARER_TOKEN not set")

    params = {"query": query, "tweet.fields": "created_at,lang", "max_results": 100}
    headers = {"Authorization": f"Bearer {bearer}"}

    with httpx.Client(timeout=30.0) as client:
        r = client.get(API_URL, params=params, headers=headers)
        r.raise_for_status()
        data = r.json()

    ts = int(time.time())
    (out_dir / f"tweets_{ts}.json").write_text(json.dumps(data, indent=2))
    print(f"Wrote {out_dir}")

if __name__ == "__main__":
    main()
