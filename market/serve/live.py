"""Live markets and model predictions for the paper-trading dashboard.

It glues together three things:
  1. market/data/api.py       fetch markets that are still open
  2. market/features.py  the feature code, reused so live features are built
                     exactly the same way as training features
  3. artifacts/models/model.joblib  the trained model, if one has been saved

Until a model exists, the "model" is just the market price itself (the
placeholder). That's a fine starting point: it can never disagree with the
market, so it never bets, and its Brier score equals the market's.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from market.data import api

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "artifacts" / "models" / "model.joblib"
PLACEHOLDER_NAME = "market price (placeholder)"


# ---------------------------------------------------------------------------
# 1. Open markets
# ---------------------------------------------------------------------------

def parse_open_market(market: dict) -> dict | None:
    """Turn one raw Gamma market into a flat dict, or None if it isn't a simple Yes/No market."""
    try:
        outcomes = json.loads(market.get("outcomes") or "[]")
        prices = json.loads(market.get("outcomePrices") or "[]")
        tokens = json.loads(market.get("clobTokenIds") or "[]")
    except (TypeError, json.JSONDecodeError):
        return None
    if outcomes != ["Yes", "No"] or len(prices) != 2 or not tokens:
        return None
    return {
        "id": str(market["id"]),
        "question": market.get("question", ""),
        "yes_token": tokens[0],
        "market_price": float(prices[0]),  # price of "Yes" = the crowd's probability
        "volume": float(market.get("volumeNum") or 0),
        "neg_risk": bool(market.get("negRisk", False)),
        "end_date": market.get("endDate", ""),
        "slug": market.get("slug", ""),
    }


def fetch_open_markets(max_markets: int = 50, min_volume: float = 10_000, closing_within_days: int = 30) -> pd.DataFrame:
    """Open Yes/No markets, biggest volume first, that end within `closing_within_days`."""
    now = datetime.now(timezone.utc)
    raw = api.fetch_markets_page(
        offset=0,
        limit=100,
        closed=False,
        active=True,
        volume_num_min=min_volume,
        end_date_min=now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        end_date_max=(now + timedelta(days=closing_within_days)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        order="volumeNum",
        ascending=False,
    )
    rows = [m for m in (parse_open_market(r) for r in raw) if m is not None]
    # Prices of exactly 0 or 1 mean the market is effectively decided; skip those.
    rows = [r for r in rows if 0.0 < r["market_price"] < 1.0]
    return pd.DataFrame(rows[:max_markets])


# ---------------------------------------------------------------------------
# 2. The model (or the placeholder)
# ---------------------------------------------------------------------------

def load_model(path: Path = MODEL_PATH):
    """Return the saved model, or None if there isn't one yet.

    To make one, at the end of scripts/train_logreg.py (or 04) add:
        import joblib
        Path("artifacts/models").mkdir(exist_ok=True)
        joblib.dump(model, "artifacts/models/model.joblib")
    where `model` is a fitted pipeline that was trained on a DataFrame
    (so it remembers the feature column names).
    """
    if not Path(path).exists():
        return None
    import joblib  # installed together with scikit-learn

    return joblib.load(path)


def describe_model(model) -> str:
    """A short name for the log, e.g. "LogisticRegression"."""
    if model is None:
        return PLACEHOLDER_NAME
    last_step = model.steps[-1][1] if hasattr(model, "steps") else model  # a Pipeline's final step
    return type(last_step).__name__


def model_feature_names(model) -> list[str]:
    """Which columns the model was trained on. sklearn remembers this when fit on a DataFrame."""
    names = getattr(model, "feature_names_in_", None)
    if names is None:
        raise ValueError(
            "The model doesn't know its feature names. Fit it on a pandas DataFrame "
            "(X_train = train[FEATURES]) rather than a numpy array."
        )
    return list(names)


def live_feature_row(market: dict, hist: pd.DataFrame, horizon_days: float) -> dict | None:
    """Features for one open market, as of right now, using build_feature_table.

    Trick: build_feature_table computes features at cutoff = closed_at - horizon_days.
    We want cutoff = now, so we pretend the market closes at now + horizon_days.
    The label is unknown (the market is still open), so we pass a dummy 0 and
    throw it away afterwards. Nothing here can leak the future: the future
    hasn't happened yet!
    """
    from market.features import build_feature_table

    now = pd.Timestamp.now(tz="UTC")
    one_market = pd.DataFrame([{
        "id": market["id"],
        "question": market["question"],
        "yes_token": market["yes_token"],
        "label": 0,  # dummy, unknown
        "volume": market["volume"],
        "neg_risk": market["neg_risk"],
        "created_at": pd.NaT,
        "closed_at": now + pd.Timedelta(days=horizon_days),
    }])
    table = build_feature_table(one_market, {market["id"]: hist}, horizon_days=horizon_days)
    if table.empty:
        return None  # not enough price history yet
    return table.iloc[0].to_dict()


def predict(model, markets: pd.DataFrame, histories: dict[str, pd.DataFrame], horizon_days: float) -> pd.Series:
    """Model probability of Yes for each market (NaN where it can't predict).

    With model=None, the placeholder just copies the market price.
    """
    if model is None:
        return markets["market_price"].copy()
    features = model_feature_names(model)
    probs = []
    for market in markets.to_dict("records"):
        hist = histories.get(market["id"])
        row = None if hist is None else live_feature_row(market, hist, horizon_days)
        if row is None:
            probs.append(float("nan"))
            continue
        X = pd.DataFrame([row])[features]
        probs.append(float(model.predict_proba(X)[0, 1]))
    return pd.Series(probs, index=markets.index)


# ---------------------------------------------------------------------------
# 3. Resolved outcomes for logged markets
# ---------------------------------------------------------------------------

def fetch_outcome(market_id: str) -> int | None:
    """1 if the market resolved Yes, 0 if No, None if still open (or 50-50/cancelled).

    Uses parse_label from market/data/dataset.py.
    """
    from market.data.dataset import parse_label

    market = api.get_json(f"{api.GAMMA}/markets/{market_id}")
    if not market.get("closed"):
        return None
    return parse_label(market.get("outcomePrices", ""))
