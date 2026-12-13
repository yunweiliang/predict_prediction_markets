# Predicting Polymarket outcomes

Can a model, standing N days before a Polymarket market closes, predict whether
it resolves "Yes" better than the market price itself?

The project downloads resolved markets and their price histories from
Polymarket's public APIs, builds leakage-free features as of a cutoff before
close, and compares models against two baselines: the base rate and the market
price.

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

## Method notes

- **No future leakage.** Every feature uses only price points at or before the
  cutoff (`closed_at` minus the horizon). `tests/test_features.py` checks this.
- **Time-based split.** Train on earlier markets and test on later ones. A random
  split would let related markets (same news, same election) appear on both sides.
- **Metrics.** Accuracy, ROC AUC, log loss and Brier score. Log loss and Brier
  grade the probabilities, which matters because a market price is a probability.
- **`volume` caveat.** The API volume covers the market's whole life, including
  trading after the cutoff, so `log_volume` is mildly leaky. Compare models with
  and without it.

## Roadmap

- Random forest and gradient boosting with time-aware cross-validation
- Calibration curves for the model versus the market price
- A Streamlit dashboard of live markets: model probability versus market price
