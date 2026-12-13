"""Feature engineering.  >>> YOU WRITE THIS FILE <<<

Book link: Hands-On ML ch. 2, "Experiment with Attribute Combinations" and
"Prepare the Data for Machine Learning Algorithms".

THE most important idea in this file: **no peeking into the future.**
We pretend we are standing at a moment called the *cutoff* (for example,
7 days before the market closed). Every feature may only use price points with
ts <= cutoff. If a feature uses anything after the cutoff, the model will look
amazing in testing and be useless in real life. This mistake is called
"data leakage", and tests/test_features.py checks for it.

    pytest tests/test_features.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def snapshot_features(hist: pd.DataFrame, cutoff: pd.Timestamp) -> dict | None:
    """Describe a market's price history as of `cutoff`.

    `hist` has columns ts (UTC datetime) and price, sorted by ts.

    Steps:
      1. Keep only rows with ts <= cutoff. If fewer than 2 rows remain, return None.
      2. Return a dict with these keys:
           price_now      last price at or before cutoff
           change_1d      price_now minus the last price at or before (cutoff - 1 day)
           change_7d      same idea with 7 days (use the first available price if
                          the history is shorter than 7 days)
           volatility_7d  standard deviation of the prices in (cutoff - 7 days, cutoff]
           n_points       number of rows kept in step 1
           age_days       (cutoff - first ts) in days, as a float

    Hints:
      * past = hist[hist["ts"] <= cutoff]
      * past["price"].iloc[-1] is the last price.
      * pd.Timedelta(days=1) lets you do date math: cutoff - pd.Timedelta(days=1)
      * .std() of a single number is NaN; that is OK, the pipeline will impute it.
    """
    # TODO: your code here
    raise NotImplementedError


def build_feature_table(
    markets: pd.DataFrame,
    histories: dict[str, pd.DataFrame],
    horizon_days: float = 7,
) -> pd.DataFrame:
    """Make the training table: one row per market, features + label.

    For every row in `markets` (from dataset.markets_to_frame):
      * cutoff = closed_at - horizon_days
      * feats = snapshot_features(histories[id], cutoff); skip the market if
        the id is missing from `histories` or feats is None
      * add these extra columns to feats:
            id, label, closed_at,
            log_volume  = np.log1p(volume)       (book ch. 2: skewed data -> log)
            neg_risk    = int(neg_risk)
            q_len       = number of characters in the question
            q_has_number = 1 if the question contains a digit, else 0

    Return pd.DataFrame(list_of_feature_dicts).

    Think about it: is `volume` from the API leaky? (It is the TOTAL volume,
    including trading after the cutoff.) Leave it in for now, then in step 04
    try training without it and compare. Write down what you notice.
    """
    # TODO: your code here
    raise NotImplementedError


def time_based_split(df: pd.DataFrame, time_col: str = "closed_at", test_frac: float = 0.2):
    """Split into (train, test) by time instead of randomly.

    Sort by time_col; the earliest (1 - test_frac) of rows are train, the rest
    are test. Every train time must be <= every test time.

    Why not train_test_split (book ch. 2)? Markets that close at the same time
    are related (same news, same election). A random split lets the model learn
    from the "future" and grades it too kindly. A time split is a fairer exam:
    train on the past, test on the future.
    """
    # TODO: your code here
    raise NotImplementedError
