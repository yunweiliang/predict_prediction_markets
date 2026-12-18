"""Paper trading: fake bets on live markets, so you can test a model for free.

It powers dashboard/app.py and keeps score for the paper trades.

The idea in one paragraph:
  For every open market we write down, BEFORE anyone knows the answer,
  what the market price is and what the model thinks. If the model is at least
  THRESHOLD points more optimistic than the market, we fake-bet $10 on Yes.
  If it is THRESHOLD points more pessimistic, we fake-bet $10 on No.
  Later, when markets close, we check who was closer: the model or the market.

The log is a CSV file that we only ever ADD rows to (append-only). We never edit
old rows. That way nobody (including future you) can quietly change a
prediction after seeing the result, which is exactly the "no peeking into the
future" rule from market/features.py, applied to real life.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DEFAULT_STAKE = 10.0      # dollars of pretend money per bet
DEFAULT_THRESHOLD = 0.05  # 5 percentage points

# The columns of the prediction log, in order.
LOG_COLUMNS = [
    "logged_at",     # when we made the prediction (UTC, ISO text)
    "market_id",
    "question",
    "end_date",      # when the market is scheduled to end
    "market_price",  # price of "Yes" when we logged it (0 to 1)
    "model_prob",    # model's probability of "Yes" (0 to 1)
    "model_name",    # which model made the prediction
    "threshold",     # the threshold that was used for this bet
    "bet_side",      # "YES", "NO" or "" (no bet)
    "stake",         # dollars bet (0 if no bet)
]


# ---------------------------------------------------------------------------
# The betting rule
# ---------------------------------------------------------------------------

def decide_bet(model_prob: float, market_price: float, threshold: float = DEFAULT_THRESHOLD) -> str:
    """Return "YES", "NO" or "" (no bet).

    edge = model_prob - market_price
      edge >= +threshold  -> the model thinks Yes is underpriced -> bet YES
      edge <= -threshold  -> the model thinks Yes is overpriced  -> bet NO
      otherwise           -> not confident enough to disagree    -> no bet
    """
    edge = model_prob - market_price
    # round() avoids floating point surprises like 0.55 - 0.50 = 0.04999999
    edge = round(edge, 9)
    if edge >= threshold:
        return "YES"
    if edge <= -threshold:
        return "NO"
    return ""


def bet_profit(bet_side: str, stake: float, market_price: float, outcome: int) -> float:
    """Profit (or loss) in dollars of one bet once the market resolved.

    On Polymarket a "Yes" share costs `market_price` and pays $1 if Yes wins.
    A "No" share costs 1 - market_price and pays $1 if No wins.
    So $10 on Yes at a price of 0.25 buys 40 shares:
        Yes wins -> 40 * $1 = $40 back, profit +$30
        No wins  -> $0 back,            profit -$10

    `outcome` is 1 if the market resolved Yes, 0 if No.
    (We ignore fees and the bid/ask spread, so real profits would be a bit lower.)
    """
    if bet_side == "" or stake == 0:
        return 0.0
    if bet_side == "YES":
        cost_per_share, won = market_price, outcome == 1
    elif bet_side == "NO":
        cost_per_share, won = 1 - market_price, outcome == 0
    else:
        raise ValueError(f"unknown bet_side: {bet_side!r}")
    if not won:
        return -stake
    shares = stake / cost_per_share
    return shares * 1.0 - stake


# ---------------------------------------------------------------------------
# The append-only log
# ---------------------------------------------------------------------------

def read_log(path: Path) -> pd.DataFrame:
    """Read the prediction log. Returns an empty table if the file doesn't exist yet."""
    if not Path(path).exists():
        return pd.DataFrame(columns=LOG_COLUMNS)
    log = pd.read_csv(path, dtype={"market_id": str, "bet_side": str}, keep_default_na=False)
    for col in ["market_price", "model_prob", "threshold", "stake"]:
        log[col] = pd.to_numeric(log[col])
    return log


def append_to_log(path: Path, rows: list[dict]) -> int:
    """Add rows to the end of the log. Never rewrites old rows. Returns how many were added."""
    if not rows:
        return 0
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows)[LOG_COLUMNS]
    write_header = not path.exists()
    new.to_csv(path, mode="a", header=write_header, index=False)  # mode="a" means append
    return len(new)


def already_logged_today(log: pd.DataFrame, market_id: str, today: str) -> bool:
    """True if this market already has a prediction logged on `today` (YYYY-MM-DD, UTC).

    We allow one prediction per market per day, so pressing the button twice
    doesn't double your bets.
    """
    if log.empty:
        return False
    same_market = log["market_id"] == str(market_id)
    same_day = log["logged_at"].str.startswith(today)
    return bool((same_market & same_day).any())


# ---------------------------------------------------------------------------
# Keeping score
# ---------------------------------------------------------------------------

def score_resolved(log: pd.DataFrame, outcomes: dict[str, int]) -> pd.DataFrame:
    """Keep only the log rows whose market has resolved, and add score columns.

    `outcomes` maps market_id -> 1 (Yes won) or 0 (No won).

    Added columns:
      outcome        1 or 0
      model_sq_err   (model_prob - outcome)^2   -> averaged, this is the model's Brier score
      market_sq_err  (market_price - outcome)^2 -> averaged, the market's Brier score
      profit         dollars won or lost on the fake bet
    """
    done = log[log["market_id"].isin(outcomes.keys())].copy()
    if done.empty:
        return done.assign(outcome=[], model_sq_err=[], market_sq_err=[], profit=[])
    done["outcome"] = done["market_id"].map(outcomes).astype(int)
    done["model_sq_err"] = (done["model_prob"] - done["outcome"]) ** 2
    done["market_sq_err"] = (done["market_price"] - done["outcome"]) ** 2
    done["profit"] = [
        bet_profit(row.bet_side, row.stake, row.market_price, row.outcome)
        for row in done.itertuples()
    ]
    return done


def summary(scored: pd.DataFrame) -> dict:
    """Headline numbers for the dashboard. Brier score: lower is better, 0 is perfect."""
    bets = scored[scored["bet_side"] != ""] if not scored.empty else scored
    return {
        "n_resolved": len(scored),
        "model_brier": scored["model_sq_err"].mean() if len(scored) else float("nan"),
        "market_brier": scored["market_sq_err"].mean() if len(scored) else float("nan"),
        "n_bets": len(bets),
        "total_staked": bets["stake"].sum() if len(bets) else 0.0,
        "total_profit": bets["profit"].sum() if len(bets) else 0.0,
        "win_rate": (bets["profit"] > 0).mean() if len(bets) else float("nan"),
    }
