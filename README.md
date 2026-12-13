# Predicting Polymarket outcomes

Can a model, standing N days before a Polymarket market closes, predict whether
it resolves "Yes" better than the market price itself?

The project downloads resolved markets and their price histories from
Polymarket's public APIs, builds leakage-free features as of a cutoff before
close, and compares models against two baselines: the base rate and the market
price.

## Status

Done:
- API client, dataset parsing and leakage-free features, covered by 17 tests
- Collection of 628 resolved Yes/No markets with price histories (step 1)
- Exploration: base rate, price plots, calibration chart (step 2)
- Baselines and logistic regression, 7 days before close (step 3)

First results, on the 78 newest of 390 usable markets (older markets and those
with too little price history are dropped):

| Model | Accuracy | AUC | Log loss | Brier |
|---|---|---|---|---|
| Base rate | 0.615 | 0.500 | 0.740 | 0.266 |
| Market price | 0.885 | 0.956 | 0.264 | 0.084 |
| Logistic regression | 0.885 | 0.969 | 0.251 | 0.076 |

The market price is a strong baseline. The model improves on it slightly, but
the test set is small, so the gap may be noise.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
```

## Layout

| Path | Purpose |
|---|---|
| `pm/api.py` | API client for the Gamma and Data APIs, with rate limiting and retries |
| `pm/dataset.py` | Raw JSON to tidy DataFrames (labels, market filtering, price histories) |
| `pm/features.py` | Features computed as of a cutoff, feature table, time-based split |
| `steps/01_collect.py` | Page through resolved markets and cache their price histories |
| `steps/02_explore.py` | Base rate, price plots, calibration chart |
| `steps/03_train.py` | Baselines, logistic regression, metrics |
| `steps/04_trees.py` | Random forest, gradient boosting, time-aware tuning |
| `pm/live.py`, `pm/paper.py` | Live market features and paper-trade bookkeeping |
| `dashboard/app.py` | Streamlit paper-trading dashboard |
| `tests/` | Unit tests for `pm/` |

## Usage

Run the steps in order from the project folder:

```bash
python steps/01_collect.py   # writes data/markets.parquet and data/history/*.json
python steps/02_explore.py
python steps/03_train.py
```

Collection is cached: if it stops partway, running it again skips markets that
are already downloaded. Set `MAX_MARKETS` in `steps/01_collect.py` to control
how many markets are fetched.

The `steps/*.py` files use `# %%` cells, so in VS Code each one can also be run
interactively like a notebook.

## Paper-trading dashboard (fake money)

```bash
streamlit run dashboard/app.py
```

It shows open Polymarket markets with the market price next to the model's
probability. "Save today's predictions" appends a timestamped row per market to
`data/paper_trades.csv` before the outcome is known. That file is append-only.

Fake betting rule (threshold and stake are adjustable in the sidebar):

- model at least 5 points above the market price: fake-bet $10 on Yes
- model at least 5 points below: fake-bet $10 on No
- otherwise: no bet

As markets close, the scorecard compares the model's Brier score with the
market's (lower is better) and tracks fake profit over time. Profits ignore fees
and the bid/ask spread, so real trading would do a little worse.

Until a model is saved, the dashboard uses the market price as a placeholder
model, which never disagrees with the market and so never bets. To use a model,
save a fitted pipeline at the end of `steps/03_train.py`:

```python
import joblib
Path("models").mkdir(exist_ok=True)
joblib.dump(model, "models/model.joblib")
```

Set "Model horizon" in the sidebar to the `HORIZON_DAYS` used for training. Prices
are fetched at most every 10 minutes.

