"""Small, polite client for Polymarket's public read-only APIs.

APIs used (no account or API key needed):
  * Gamma API  https://gamma-api.polymarket.com   -> market metadata
  * Data API   https://data-api.polymarket.com    -> price history for one outcome token

Rate limits: wait 0.2 s between requests to be polite.
"""

from __future__ import annotations


import time 
import requests 

GAMMA = "https://gamma-api.polymarket.com"
DATA = "https://data-api.polymarket.com"
PAUSE_SECONDS = 0.2
TIMEOUT_SECONDS = 30

_session = requests.Session() 
_session.headers.update({"User-Agent": "python-requests-client/0.1"})

def get_json(url: str, params: dict | None = None, max_retries: int = 5):
    """GET a URL and return parsed JSON. Retry with backoff on 429 / 5xx."""
    for attempt in range(max_retries):
        time.sleep(PAUSE_SECONDS)
        resp = _session.get(url, params=params, timeout=TIMEOUT_SECONDS)
        if resp.status_code == 429 or resp.status_code >= 500:
            wait = 2 ** attempt 
            print(f"    server said {resp.status_code}, retrying in {wait}s...")
            time.sleep(wait)
            continue 
        resp.raise_for_status() 
        return resp.json() 
    raise RuntimeError(f"Gave up after {max_retries} retries: {url}")



def fetch_markets_page(cursor: str | None = None, limit: int = 100, **filters) -> tuple[list[dict], str | None]:
    """Return ONE page of markets plus the cursor for the next page (None at the end).

    Uses the keyset endpoint: offset paging stops working after about 2,000 rows (HTTP 422).
    """
    params = {"limit": limit}
    if cursor:
        params["after_cursor"] = cursor
    for key, value in filters.items():
        params[key] = str(value).lower() if isinstance(value, bool) else value
    body = get_json(f"{GAMMA}/markets/keyset", params)
    return body.get("markets", []), body.get("next_cursor") or None


def fetch_price_history(token_id: str, bucket_seconds: int = 86400) -> list[dict]:
    """Return the full price history of one outcome token (follow the cursor)."""
    points: list[dict] = []
    params = {"token_id": token_id, "interval": "max", "bucket_seconds": bucket_seconds} 
    while True:
        body = get_json(f"{DATA}/v2/prices-history", params) 
        points.extend(body.get("data", []))
        cursor = (body.get("pagination") or {}).get("next_cursor")
        if not cursor:
            return points 
        params = {"token_id": token_id, "cursor": cursor}