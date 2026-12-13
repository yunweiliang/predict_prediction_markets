"""Turn raw API JSON into tidy pandas tables.  >>> YOU WRITE THIS FILE <<<

Book link: Hands-On ML ch. 2, "Get the Data" and "Prepare the Data".

Each function has a docstring that says exactly what it must do, plus hints.
Run the tests to check your work:

    pytest tests/test_dataset.py -v

Red means "not done yet", green means it works. Do them in order.
"""

from __future__ import annotations

import json

import pandas as pd


def parse_label(outcome_prices: str) -> int | None:
    """Turn a resolved market's outcomePrices into a 0/1 label for "Yes".

    The API gives outcomePrices as a *string that contains JSON*, e.g.
        '["1", "0"]'     -> Yes won  -> return 1
        '["0", "1"]'     -> No won   -> return 0
        '["0.5", "0.5"]' -> resolved 50-50 (cancelled / ambiguous) -> return None
    Anything else (still trading, weird values) -> return None.

    Hints:
      * json.loads('["1", "0"]') gives the Python list ["1", "0"].
      * The items are strings; convert with float().
    """
    # TODO: your code here
    raise NotImplementedError


def is_clean_binary(market: dict, min_volume: float = 10_000) -> bool:
    """Return True if this market is a good training example.

    Keep a market only if ALL of these are true:
      1. market["outcomes"] is exactly '["Yes", "No"]'   (a string!)
      2. parse_label(market["outcomePrices"]) is not None (it resolved to 0 or 1)
      3. market.get("volumeNum", 0) >= min_volume          (people actually traded it)
      4. market.get("clobTokenIds") is truthy               (we need it to fetch prices)

    Why: sports markets use team names as outcomes, which complicates "Yes";
    50-50 resolutions have no clear answer; tiny markets have noisy prices.
    """
    # TODO: your code here
    raise NotImplementedError


def markets_to_frame(markets: list[dict]) -> pd.DataFrame:
    """Convert a list of clean market dicts into a DataFrame, one row per market.

    Required columns (exact names, the tests check them):
        id          str
        question    str
        yes_token   str   first item of json.loads(market["clobTokenIds"])
        label       int   parse_label(market["outcomePrices"])
        volume      float market["volumeNum"]
        neg_risk    bool  market.get("negRisk", False)  (True = one of many options, e.g. "Who will win the election?")
        created_at  UTC datetime from market["createdAt"]
        closed_at   UTC datetime from market["closedTime"]

    Hints:
      * Build a list of plain dicts, then pd.DataFrame(rows).
      * pd.to_datetime(series, utc=True, format="mixed") parses both
        "2025-06-02 22:44:19+00" and "2025-04-25T20:54:45.094006Z".

    Gotcha worth knowing: closedTime can be MONTHS before endDate (a "by June 1"
    market can resolve Yes in March). Always use closed_at as "when the answer
    became known", never endDate.
    """
    # TODO: your code here
    raise NotImplementedError


def history_to_frame(points: list[dict]) -> pd.DataFrame:
    """Convert api.fetch_price_history() output into a DataFrame.

    Columns: ts (UTC datetime), price (float). Sorted by ts, oldest first.
    Return an empty DataFrame with those two columns if points is empty.

    Hint: pd.to_datetime(df["timestamp"], unit="s", utc=True)
    """
    # TODO: your code here
    raise NotImplementedError
