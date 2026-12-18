"""Paper-trading dashboard: fake bets on live Polymarket markets.

Run it from the repo folder:

    streamlit run dashboard/app.py

It opens in your browser. Nothing here spends real money: "bets" are rows in
data/paper_trades.csv. The logic lives in market/serve/paper.py and market/serve/live.py; this file
is only the page layout.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from market.data import api
from market.serve import live, paper  # noqa: E402
from market.data.dataset import history_to_frame  # noqa: E402

LOG_PATH = ROOT / "data" / "paper_trades.csv"
OUTCOMES_PATH = ROOT / "data" / "paper_outcomes.csv"  # cache: resolved markets never change

st.set_page_config(page_title="Paper trading", layout="wide")
st.title("Paper trading: my model vs the market")
st.caption("Fake money only. Every prediction is saved with a timestamp before the answer is known.")

# ---------------------------------------------------------------------------
# Sidebar settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    threshold_pts = st.slider(
        "Bet when model and market differ by at least (points)", 1, 25, int(paper.DEFAULT_THRESHOLD * 100),
        help="5 means: bet Yes if the model says 65% and the market says 60% or less.",
    )
    threshold = threshold_pts / 100
    stake = st.number_input("Fake stake per bet ($)", min_value=1.0, value=paper.DEFAULT_STAKE, step=1.0)
    horizon_days = st.number_input(
        "Model horizon (days)", min_value=1, value=7,
        help="Use the same HORIZON_DAYS you trained with in scripts/train_logreg.py.",
    )
    st.divider()
    closing_within = st.slider("Only markets ending within (days)", 1, 90, 30)
    min_volume = st.number_input("Minimum volume ($)", min_value=0, value=10_000, step=5_000)
    max_markets = st.slider("How many markets", 5, 100, 30)
    if st.button("Refresh live data"):
        st.cache_data.clear()

# ---------------------------------------------------------------------------
# Model status
# ---------------------------------------------------------------------------
model = live.load_model()
model_name = live.describe_model(model)



# ---------------------------------------------------------------------------
# Live data (cached for 10 minutes so we are polite to the API)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=600, show_spinner="Fetching open markets...")
def get_markets(max_markets, min_volume, closing_within):
    return live.fetch_open_markets(max_markets, min_volume, closing_within)


@st.cache_data(ttl=600, show_spinner="Fetching price histories...")
def get_histories(token_by_id: dict[str, str]) -> dict[str, pd.DataFrame]:
    return {mid: history_to_frame(api.fetch_price_history(tok)) for mid, tok in token_by_id.items()}


try:
    markets = get_markets(max_markets, min_volume, closing_within)
except Exception as err:  # network trouble shouldn't crash the whole page
    st.error(f"Couldn't reach Polymarket: {err}")
    st.stop()

if markets.empty:
    st.warning("No open markets match these settings. Try a longer window or lower minimum volume.")
    st.stop()

model_status = ""
try:
    histories = {} if model is None else get_histories(dict(zip(markets["id"], markets["yes_token"])))
    markets["model_prob"] = live.predict(model, markets, histories, horizon_days)
except NotImplementedError:
    model_status = (
        "The saved model needs functions in `market/data/dataset.py` or `market/features.py` that are not "
        "implemented yet, so live features can't be built. Showing the placeholder instead."
    )
except (KeyError, ValueError) as err:
    model_status = f"The model couldn't score live markets ({err}). Showing the placeholder instead."

if model_status:
    st.warning(model_status)
    model, model_name = None, live.PLACEHOLDER_NAME
    markets["model_prob"] = live.predict(None, markets, {}, horizon_days)
elif model is None:
    st.info(
        "**No trained model yet**, so the placeholder model is the market price itself. "
        "It always agrees with the market, so it never bets. That's expected! "
        "Save a model to `artifacts/models/model.joblib` (see the README) and reload this page."
    )
else:
    st.success(f"Using the saved model from `artifacts/models/model.joblib`: **{model_name}**")

markets["edge"] = markets["model_prob"] - markets["market_price"]
markets["bet"] = [
    "" if pd.isna(p) else paper.decide_bet(p, q, threshold)
    for p, q in zip(markets["model_prob"], markets["market_price"])
]
markets["link"] = "https://polymarket.com/market/" + markets["slug"]

# ---------------------------------------------------------------------------
# 1. Live markets
# ---------------------------------------------------------------------------
st.header("1. Open markets right now")
n_bets = (markets["bet"] != "").sum()
st.write(
    f"{len(markets)} markets. With a {threshold_pts}-point threshold the model would bet on **{n_bets}** of them."
)

st.dataframe(
    markets[["question", "market_price", "model_prob", "edge", "bet", "end_date", "link"]],
    hide_index=True,
    width="stretch",
    column_config={
        "question": st.column_config.TextColumn("Question", width="large"),
        "market_price": st.column_config.ProgressColumn("Market says Yes", format="percent", min_value=0, max_value=1),
        "model_prob": st.column_config.ProgressColumn("Model says Yes", format="percent", min_value=0, max_value=1),
        "edge": st.column_config.NumberColumn("Model minus market", format="percent"),
        "bet": st.column_config.TextColumn("Fake bet"),
        "end_date": st.column_config.TextColumn("Ends"),
        "link": st.column_config.LinkColumn("Polymarket", display_text="open"),
    },
)
if markets["model_prob"].isna().any():
    st.caption("Blank model probability = not enough price history to build features; those markets are skipped.")

# Log button
log = paper.read_log(LOG_PATH)
now = datetime.now(timezone.utc)
today = now.strftime("%Y-%m-%d")

if st.button(f"Save today's predictions ({len(markets)} markets)", type="primary"):
    rows = []
    for m in markets.to_dict("records"):
        if pd.isna(m["model_prob"]) or paper.already_logged_today(log, m["id"], today):
            continue
        rows.append({
            "logged_at": now.isoformat(timespec="seconds"),
            "market_id": m["id"],
            "question": m["question"],
            "end_date": m["end_date"],
            "market_price": m["market_price"],
            "model_prob": round(float(m["model_prob"]), 4),
            "model_name": model_name,
            "threshold": threshold,
            "bet_side": m["bet"],
            "stake": stake if m["bet"] else 0.0,
        })
    added = paper.append_to_log(LOG_PATH, rows)
    st.toast(f"Saved {added} new predictions" + (" (others were already saved today)" if added < len(markets) else ""))
    log = paper.read_log(LOG_PATH)

# ---------------------------------------------------------------------------
# 2. Scorecard
# ---------------------------------------------------------------------------
st.header("2. Scorecard on markets that have closed")

if log.empty:
    st.write("No predictions saved yet. Press the button above, then come back after some markets close.")
    st.stop()


@st.cache_data(ttl=600, show_spinner="Checking which saved markets have closed...")
def get_new_outcomes(market_ids: tuple[str, ...]) -> dict[str, int]:
    found = {}
    for mid in market_ids:
        outcome = live.fetch_outcome(mid)
        if outcome is not None:
            found[mid] = outcome
    return found


# Load outcomes we already know, then only ask the API about the rest.
known = {}
if OUTCOMES_PATH.exists():
    cached = pd.read_csv(OUTCOMES_PATH, dtype={"market_id": str})
    known = dict(zip(cached["market_id"], cached["outcome"].astype(int)))
unknown = tuple(sorted(set(log["market_id"]) - set(known)))

try:
    new = get_new_outcomes(unknown)
except NotImplementedError:
    st.warning("Scoring needs `parse_label` in `market/data/dataset.py`, which is not implemented yet.")
    new = {}
except Exception as err:
    st.error(f"Couldn't check outcomes: {err}")
    new = {}

if new:
    known.update(new)
    OUTCOMES_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"market_id": list(known), "outcome": list(known.values())}).to_csv(OUTCOMES_PATH, index=False)

model_names = sorted(log["model_name"].unique())
chosen = st.selectbox("Model", model_names, index=model_names.index(model_name) if model_name in model_names else 0)
scored = paper.score_resolved(log[log["model_name"] == chosen], known)
s = paper.summary(scored)

pending = log[(log["model_name"] == chosen) & ~log["market_id"].isin(known.keys())]["market_id"].nunique()
st.write(f"{s['n_resolved']} saved predictions have resolved; {pending} markets still open.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Model Brier score", "n/a" if s["n_resolved"] == 0 else f"{s['model_brier']:.4f}",
          help="Average of (probability - outcome)^2. Lower is better. 0 is perfect, 0.25 is a coin flip.")
c2.metric("Market Brier score", "n/a" if s["n_resolved"] == 0 else f"{s['market_brier']:.4f}",
          help="The same score for the market price. Beating this means the model knows something the crowd doesn't.")
c3.metric("Fake profit", f"${s['total_profit']:+,.2f}", help=f"On {s['n_bets']} bets, ${s['total_staked']:,.0f} staked.")
c4.metric("Bets won", "n/a" if s["n_bets"] == 0 else f"{s['win_rate']:.0%}",
          help="Winning a low share of long-shot bets can still be profitable, so watch profit too.")

bets = scored[scored["bet_side"] != ""].sort_values("logged_at") if not scored.empty else scored
if len(bets):
    st.subheader("Fake profit over time")
    bets = bets.assign(cumulative_profit=bets["profit"].cumsum(), date=pd.to_datetime(bets["logged_at"]))
    st.line_chart(bets, x="date", y="cumulative_profit", y_label="Cumulative profit ($)", x_label="Bet placed")

if len(scored):
    st.subheader("Resolved predictions")
    st.dataframe(
        scored[["logged_at", "question", "market_price", "model_prob", "bet_side", "outcome", "profit"]],
        hide_index=True,
        width="stretch",
        column_config={
            "market_price": st.column_config.NumberColumn("Market", format="percent"),
            "model_prob": st.column_config.NumberColumn("Model", format="percent"),
            "outcome": st.column_config.NumberColumn("Resolved Yes?"),
            "profit": st.column_config.NumberColumn("Profit", format="dollar"),
        },
    )

with st.expander("Full prediction log (append-only)"):
    st.dataframe(log, hide_index=True, width="stretch")
    st.download_button("Download CSV", LOG_PATH.read_bytes(), file_name="paper_trades.csv")
