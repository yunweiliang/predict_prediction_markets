"""Turn raw API JSON into tidy pandas tables.

Run the tests with:

    pytest tests/test_dataset.py -v
"""

from __future__ import annotations

import json

import pandas as pd


def parse_label(outcome_prices: str) -> int | None:
    try:
        yes, no = map(float, json.loads(outcome_prices))
    except (ValueError, TypeError):
        return None 
    if yes == 1 and no == 0:
        return 1
    if yes == 0 and no == 1:
        return 0
    return None 

def is_clean_binary(market: dict, min_volume: float = 10_000) -> bool:
    """Return True if this market is a good training example.

    Keep a market only if ALL of these are true:
      1. market["outcomes"] is exactly '["Yes", "No"]'   (a string!)
      2. parse_label(market["outcomePrices"]) is not None (it resolved to 0 or 1)
      3. market.get("volumeNum", 0) >= min_volume          (people actually traded it)
      4. market.get("clobTokenIds") is truthy               (we need it to fetch prices)

    Excludes multi-outcome markets (e.g. sports markets use team names as
    outcomes), 50-50 resolutions (no clear answer) and tiny markets (noisy prices).
    """
    return (
        market.get("outcomes") == '["Yes", "No"]'
        and parse_label(market.get("outcomePrices")) is not None 
        and market.get("volumeNum", 0) >= min_volume
        and bool(market.get("clobTokenIds"))
    )

def markets_to_frame(markets: list[dict]) -> pd.DataFrame:
    """Convert a list of clean market dicts into a DataFrame, one row per market.

    Columns:
        id          str
        question    str
        yes_token   str   first item of json.loads(market["clobTokenIds"])
        label       int   parse_label(market["outcomePrices"])
        volume      float market["volumeNum"]
        neg_risk    bool  market.get("negRisk", False)  (True = one of many options, e.g. "Who will win the election?")
        created_at  UTC datetime from market["createdAt"]
        closed_at   UTC datetime from market["closedTime"] (Note: closed time is when answer is known, not end date of market)
    """
    rows = []
    for m in markets:
        rows.append({
            "id": m["id"],
            "question": m["question"],
            "yes_token": json.loads(m["clobTokenIds"])[0],
            "label": parse_label(m["outcomePrices"]),
            "volume": float(m["volumeNum"]),
            "neg_risk": bool(m.get("negRisk", False)),
            "created_at": m["createdAt"],
            "closed_at": m["closedTime"],
        })
    df = pd.DataFrame(rows)
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True, format="mixed")
    df["closed_at"] = pd.to_datetime(df["closed_at"], utc=True, format="mixed")
    return df 


def history_to_frame(points: list[dict]) -> pd.DataFrame:
    """Convert api.fetch_price_history() output into a DataFrame.

    Columns: ts (UTC datetime), price (float). Sorted by ts, oldest first.
    Return an empty DataFrame with those two columns if points is empty.
    """
    if not points:
        return pd.DataFrame(
            {"ts": pd.to_datetime([], utc=True), "price": pd.Series([], dtype="float64")}
        )
    df = pd.DataFrame(points)
    df["ts"] = pd.to_datetime(df["timestamp"], unit="s", utc=True) 
    return df[["ts", "price"]].sort_values("ts").reset_index(drop=True)
