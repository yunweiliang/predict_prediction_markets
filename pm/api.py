"""Small, polite client for Polymarket's public read-only APIs.

This file is "plumbing", so it is already written for you. Read it once so you
know what each function returns, then move on to steps/01_collect.py.

APIs used (no account or API key needed):
  * Gamma API  https://gamma-api.polymarket.com   -> market metadata (question, volume, outcome...)
  * Data API   https://data-api.polymarket.com    -> price history for one outcome token

Rate limits (Dec 2026, from docs.polymarket.com/api-reference/rate-limits):
  * Gamma /markets: 300 requests per 10 seconds
  * Data API /v2/prices-history: 200 requests per 10 seconds
Polymarket slows you down (throttles) rather than banning you when you go over,
but we still pause between calls so we are a good citizen. One request every
0.2 s is ~50 per 10 s, far below both limits.
"""

from __future__ import annotations

import time

import requests

GAMMA = "https://gamma-api.polymarket.com"
DATA = "https://data-api.polymarket.com"

# A generic name is fine. Do not put personal info (like your email) here.
_session = requests.Session()
_session.headers.update({"User-Agent": "polymarket-ml-learning-project/0.1"})

PAUSE_SECONDS = 0.2  # wait between every request


def get_json(url: str, params: dict | None = None, max_retries: int = 5):
    """GET a URL and return parsed JSON.

    Retries with exponential backoff (1 s, 2 s, 4 s, ...) when the server says
    "too many requests" (429) or has a temporary error (5xx). Any other error
    is raised immediately so you notice it.
    """
    for attempt in range(max_retries):
        time.sleep(PAUSE_SECONDS)
        resp = _session.get(url, params=params, timeout=30)
        if resp.status_code == 429 or resp.status_code >= 500:
            wait = 2 ** attempt
            print(f"  server said {resp.status_code}, retrying in {wait}s...")
            time.sleep(wait)
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError(f"Gave up after {max_retries} retries: {url}")


def fetch_markets_page(offset: int = 0, limit: int = 100, **filters) -> list[dict]:
    """Return ONE page of markets from the Gamma API (a list of dicts).

    The server returns at most 100 markets per call, so to get more you call
    this again with offset=100, 200, ... until a page comes back empty.

    Useful filters (pass as keyword arguments):
        closed=True                  only finished markets
        volume_num_min=10000         skip tiny markets nobody traded
        end_date_min="2025-01-01T00:00:00Z"
        end_date_max="2026-12-01T00:00:00Z"
        order="endDate", ascending=True
    Python True/False are turned into "true"/"false" for you.
    """
    params = {"limit": limit, "offset": offset}
    for key, value in filters.items():
        params[key] = str(value).lower() if isinstance(value, bool) else value
    return get_json(f"{GAMMA}/markets", params)


def fetch_price_history(token_id: str, bucket_seconds: int = 86400) -> list[dict]:
    """Return the full price history of one outcome token.

    Each point looks like {"timestamp": 1730851200, "price": 0.58, "resolution_seconds": 86400}
    where timestamp is Unix seconds (UTC) and price is between 0 and 1.
    bucket_seconds=86400 gives one point per day; 3600 gives hourly (the
    minimum allowed with interval="max" is 600).
    """
    points: list[dict] = []
    params = {"token_id": token_id, "interval": "max", "bucket_seconds": bucket_seconds}
    while True:
        body = get_json(f"{DATA}/v2/prices-history", params)
        points.extend(body.get("data", []))
        cursor = (body.get("pagination") or {}).get("next_cursor")
        if not cursor:
            return points
        params = {"token_id": token_id, "cursor": cursor}
