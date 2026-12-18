"""Checks for market/features.py. Run: pytest tests/test_features.py -v"""

import numpy as np
import pandas as pd
import pytest

from market.features import build_feature_table, snapshot_features, time_based_split


def daily_history(start="2025-01-01", prices=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)):
    ts = pd.date_range(start, periods=len(prices), freq="D", tz="UTC")
    return pd.DataFrame({"ts": ts, "price": list(prices)})


def test_snapshot_basic():
    hist = daily_history()
    cutoff = pd.Timestamp("2025-01-08", tz="UTC")  # 8th row, price 0.9
    f = snapshot_features(hist, cutoff)
    assert f["price_now"] == pytest.approx(0.9)
    assert f["change_1d"] == pytest.approx(0.9 - 0.8)
    assert f["change_7d"] == pytest.approx(0.9 - 0.2)
    assert f["n_points"] == 8
    assert f["age_days"] == pytest.approx(7.0)
    assert f["volatility_7d"] == pytest.approx(np.std([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], ddof=1))


def test_snapshot_does_not_peek_into_the_future():
    """Changing prices AFTER the cutoff must not change any feature."""
    cutoff = pd.Timestamp("2025-01-05", tz="UTC")
    a = daily_history()
    b = a.copy()
    b.loc[b["ts"] > cutoff, "price"] = 0.0001  # wildly different future
    assert snapshot_features(a, cutoff) == snapshot_features(b, cutoff), "LEAKAGE: features used data after the cutoff"


def test_snapshot_too_little_data():
    hist = daily_history()
    assert snapshot_features(hist, pd.Timestamp("2025-01-01", tz="UTC")) is None  # only 1 point
    assert snapshot_features(hist, pd.Timestamp("2024-12-01", tz="UTC")) is None  # no points


def test_build_feature_table():
    markets = pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "question": ["Will X happen by 2026?", "Will Y win?", "No history here?"],
            "label": [1, 0, 1],
            "volume": [1000.0, 50000.0, 9.0],
            "neg_risk": [False, True, False],
            "closed_at": pd.to_datetime(["2025-01-10", "2025-01-10", "2025-01-10"], utc=True),
        }
    )
    histories = {"a": daily_history(), "b": daily_history(prices=[0.5] * 10)}
    table = build_feature_table(markets, histories, horizon_days=2)
    assert sorted(table["id"]) == ["a", "b"], "market 'c' has no history and should be skipped"
    row = table.set_index("id").loc["a"]
    assert row["price_now"] == pytest.approx(0.9)  # cutoff = Jan 8
    assert row["log_volume"] == pytest.approx(np.log1p(1000))
    assert row["q_has_number"] == 1 and row["q_len"] == len("Will X happen by 2026?")
    assert table.set_index("id").loc["b", "neg_risk"] == 1


def test_time_based_split():
    df = pd.DataFrame({"closed_at": pd.date_range("2025-01-01", periods=10, freq="D", tz="UTC").to_series().sample(frac=1, random_state=0).values, "x": range(10)})
    train, test = time_based_split(df, "closed_at", test_frac=0.2)
    assert len(train) == 8 and len(test) == 2
    assert train["closed_at"].max() <= test["closed_at"].min()
