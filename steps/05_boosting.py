# %% [markdown]
# # Step 5: Gradient boosting vs. the other models
#
# Run from the project folder:  `python steps/05_boosting.py`
#
# Trains sklearn's HistGradientBoostingClassifier and compares it, on the same
# time-based split as step 3, with:
#   * base rate         (always predict the training share of "Yes")
#   * market price      (price_now as the probability of "Yes")
#   * logistic regression (same pipeline as step 3)
#   * random forest
#
# Metrics: accuracy, AUC, log loss, Brier (lower is better for the last two).
#
# This file is separate from steps/04_trees.py so the TODOs there stay yours.
# It does not save a model, so models/model.joblib (used by the dashboard) is
# left alone.

# %%
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pm.dataset import history_to_frame
from pm.features import build_feature_table, time_based_split

DATA = Path(__file__).resolve().parents[1] / "data"
HORIZON_DAYS = 7
TEST_SPLIT_FRAC = 0.2
SEED = 42

# %% Load data (same as step 3)
markets = pd.read_parquet(DATA / "markets.parquet")

histories = {}
for path in (DATA / "history").glob("*.json"):
    histories[path.stem] = history_to_frame(json.loads(path.read_text()))

print(len(markets), "markets,", len(histories), "histories")

# %% Feature table and time-based split (same as step 3)
table = build_feature_table(markets, histories, horizon_days=HORIZON_DAYS)
train, test = time_based_split(table, "closed_at", test_frac=TEST_SPLIT_FRAC)
print(len(train), "train rows", len(test), "test rows")

FEATURES = [
    "price_now", "change_1d", "change_7d", "volatility_7d",
    "age_days", "neg_risk", "q_len", "q_has_number",
]
X_train, y_train = train[FEATURES], train["label"]
X_test, y_test = test[FEATURES], test["label"]


# %% Metrics
def metrics(y_true, prob_yes) -> dict:
    prob_yes = np.asarray(prob_yes, dtype=float)
    return {
        "Accuracy": accuracy_score(y_true, prob_yes >= 0.5),
        "AUC": roc_auc_score(y_true, prob_yes),
        "Log loss": log_loss(y_true, np.clip(prob_yes, 1e-6, 1 - 1e-6), labels=[0, 1]),
        "Brier": brier_score_loss(y_true, prob_yes),
    }


probs: dict[str, np.ndarray] = {}

# %% Baselines
probs["Base rate"] = np.full(len(y_test), y_train.mean())
probs["Market price"] = X_test["price_now"].to_numpy()

# %% Logistic regression (same as step 3)
lr = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000),
)
lr.fit(X_train, y_train)
probs["Logistic regression"] = lr.predict_proba(X_test)[:, 1]

# %% Random forest (trees need no scaling, but sklearn's forest needs no NaN)
rf = make_pipeline(
    SimpleImputer(strategy="median"),
    RandomForestClassifier(n_estimators=300, min_samples_leaf=20, random_state=SEED),
)
rf.fit(X_train, y_train)
probs["Random forest"] = rf.predict_proba(X_test)[:, 1]

# %% Gradient boosting
# HistGradientBoostingClassifier handles NaN (volatility_7d) by itself, so no
# imputer. The dataset is small (a few hundred training rows), so the settings
# lean towards a simple model: a low learning rate, small trees, and at least
# 20 markets per leaf. Step 4c is where to tune these with TimeSeriesSplit.
hgb = HistGradientBoostingClassifier(
    learning_rate=0.05,
    max_iter=200,
    max_leaf_nodes=15,
    min_samples_leaf=20,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=SEED,
)
hgb.fit(X_train, y_train)
probs["Gradient boosting"] = hgb.predict_proba(X_test)[:, 1]

# %% Comparison table
results = pd.DataFrame({name: metrics(y_test, p) for name, p in probs.items()}).T
print()
print(results.round(3).to_string())


# %% Is gradient boosting really better than the market price?
# The test set is small, so a small gap can be luck. Resample the test markets
# with replacement many times and look at how often the model's Brier score
# beats the market's. If the 95% interval of the difference contains 0, the
# gap is not clearly real.
def bootstrap_brier_gap(y_true, prob_model, prob_market, n_boot=2000, seed=SEED):
    y_true = np.asarray(y_true)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    gaps = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        gaps[i] = (
            brier_score_loss(y_true[idx], prob_model[idx])
            - brier_score_loss(y_true[idx], prob_market[idx])
        )
    return gaps


for name in ["Logistic regression", "Random forest", "Gradient boosting"]:
    gaps = bootstrap_brier_gap(y_test, probs[name], probs["Market price"])
    lo, hi = np.percentile(gaps, [2.5, 97.5])
    print(
        f"{name:>20}: Brier minus market = {gaps.mean():+.4f} "
        f"(95% interval {lo:+.4f} to {hi:+.4f}), "
        f"beats market in {np.mean(gaps < 0):.0%} of resamples"
    )
