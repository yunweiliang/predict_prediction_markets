"""Feature engineering.

Key rule: no peeking into the future. Features are computed as of a *cutoff*
(for example, 7 days before the market closed) and may only use price points
with ts <= cutoff. Using anything after the cutoff is data leakage: the model
looks great in testing and fails in real use. tests/test_features.py checks this.

    pytest tests/test_features.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def snapshot_features(hist: pd.DataFrame, cutoff: pd.Timestamp) -> dict | None:
    """Describe a market's price history as of `cutoff`.

    `hist` has columns ts (UTC datetime) and price, sorted by ts.

    Keeps only rows with ts <= cutoff and returns None if fewer than 2 remain.
    Otherwise returns a dict with:
        price_now      last price at or before cutoff
        change_1d      price_now minus the last price at or before (cutoff - 1 day)
        change_7d      same with 7 days (uses the first price if history is shorter)
        volatility_7d  standard deviation of prices in (cutoff - 7 days, cutoff]
        n_points       number of rows kept
        age_days       (cutoff - first ts) in days, as a float

    volatility_7d is NaN when only one price falls in the window; the model
    pipeline imputes it.
    """
    past = hist[hist["ts"] <= cutoff] 
    if len(past) < 2:
        return None 
    def price_at(t):
        """Last price at or before time t (first if none)."""
        before = past[past["ts"] <= t]
        return before["price"].iloc[-1] if len(before) else past["price"].iloc[0]

    price_now = past["price"].iloc[-1]
    week = past[past["ts"] > cutoff - pd.Timedelta(days=7)]
    return {
        "price_now": price_now,
        "change_1d": price_now - price_at(cutoff - pd.Timedelta(days=1)),
        "change_7d": price_now - price_at(cutoff - pd.Timedelta(days=7)),
        "volatility_7d": week["price"].std(),
        "n_points": len(past), 
        "age_days": (cutoff - past["ts"].iloc[0]).total_seconds() / 86400,
    }
    


def build_feature_table(
    markets: pd.DataFrame,
    histories: dict[str, pd.DataFrame],
    horizon_days: float = 7,
) -> pd.DataFrame:
    """Make the training table: one row per market, features + label.

    For every row in `markets` (from dataset.markets_to_frame):
      * cutoff = closed_at - horizon_days
      * feats = snapshot_features(histories[id], cutoff); the market is skipped
        if its id is missing from `histories` or feats is None
      * extra columns added to feats:
            id, label, closed_at,
            log_volume   = np.log1p(volume)   (volume is heavily skewed)
            neg_risk     = int(neg_risk)
            q_len        = number of characters in the question
            q_has_number = 1 if the question contains a digit, else 0

    Note: `volume` from the API is the total volume, including trading after
    the cutoff, so log_volume is mildly leaky. Compare models with and without it.
    """
    rows = []
    for m in markets.itertuples():
        if m.id not in histories:
            continue
        cutoff = m.closed_at - pd.Timedelta(days=horizon_days)
        feats = snapshot_features(histories[m.id], cutoff)
        if feats is None:
            continue
        feats.update(
            id=m.id,
            label=m.label,
            closed_at=m.closed_at,
            log_volume=np.log1p(m.volume),
            neg_risk=int(m.neg_risk),
            q_len=len(m.question),
            q_has_number=int(any(ch.isdigit() for ch in m.question)),
        )
        rows.append(feats)
    return pd.DataFrame(rows)

def time_based_split(df: pd.DataFrame, time_col: str = "closed_at", test_frac: float = 0.2):
    """Split into (train, test) by time instead of randomly.

    Sort by time_col; the earliest (1 - test_frac) of rows are train, the rest
    are test. Every train time must be <= every test time.

    A random split (train_test_split) is avoided because markets that close at
    the same time are related (same news, same election). It lets the model
    learn from the "future" and scores it too kindly. A time split trains on
    the past and tests on the future.
    """
    df = df.sort_values(time_col)
    cut = round(len(df) * (1 - test_frac))
    return df.iloc[:cut], df.iloc[cut:]
