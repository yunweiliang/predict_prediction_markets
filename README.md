# Can ML beat the market? A Polymarket learning project

Question: **standing N days before a Polymarket market closes, can a model predict
whether it resolves "Yes" better than the market price itself?**

The full explainer (what the API data looks like, rate limits, terms, why this
question, and the chapter-by-chapter plan) is in the project doc. This folder is
the code.

## Setup (once)

```bash
cd polymarket-ml
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest            # 17 red tests = 17 things for you to build
```

## Who writes what

| File | Who | What |
|---|---|---|
| `pm/api.py` | done for you | polite API client with retries and backoff |
| `pm/dataset.py` | **you** | raw JSON -> tidy DataFrames (tests: `tests/test_dataset.py`) |
| `pm/features.py` | **you** | features without leakage, time split (tests: `tests/test_features.py`) |
| `steps/01_collect.py` | **you** (guided) | page through markets, cache price histories |
| `steps/02_explore.py` | **you** | base rate, plots, calibration chart |
| `steps/03_train.py` | **you** (guided) | baselines, logistic regression, metrics |
| `steps/04_trees.py` | **you** | random forest, boosting, time-aware tuning |
| `tests/` | done for you | instant feedback: green = correct |

## Order

1. Read `pm/api.py` (5 min).
2. Make `tests/test_dataset.py` pass: `pytest tests/test_dataset.py -v`
3. Fill in `steps/01_collect.py`, run it. Start with `MAX_MARKETS = 1_000`.
4. Make `tests/test_features.py` pass.
5. `steps/02_explore.py`: answer the questions in comments.
6. `steps/03_train.py`, then `steps/04_trees.py`.
7. Stretch: a Streamlit dashboard of live markets, model probability vs market price.

The `steps/*.py` files use `# %%` cells: in VS Code, click "Run Cell" above each
one to run it like a notebook.

Stuck for more than 30 minutes on one TODO? Ask for a hint, not the answer.
