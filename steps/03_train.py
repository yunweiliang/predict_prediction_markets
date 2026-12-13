# %% [markdown]
# # Step 3: Build features, set a baseline, train your first models
# Book: ch. 2 (pipelines), ch. 3 (classification metrics), ch. 4 (logistic regression).
#
# The question: standing 7 days before a market closes, can we predict whether
# it resolves Yes, better than just trusting the market price?

# %%
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pm.dataset import history_to_frame
from pm.features import build_feature_table, time_based_split

DATA = Path(__file__).resolve().parents[1] / "data"
HORIZON_DAYS = 7

markets = pd.read_parquet(DATA / "markets.parquet")
histories = {}
for path in (DATA / "history").glob("*.json"):
    histories[path.stem] = history_to_frame(json.loads(path.read_text()))

table = build_feature_table(markets, histories, horizon_days=HORIZON_DAYS)
train, test = time_based_split(table, "closed_at", test_frac=0.2)
print(len(train), "train rows,", len(test), "test rows")

FEATURES = ["price_now", "change_1d", "change_7d", "volatility_7d", "age_days", "log_volume", "neg_risk", "q_len", "q_has_number"]
X_train, y_train = train[FEATURES], train["label"]
X_test, y_test = test[FEATURES], test["label"]

# %% [markdown]
# ## 3a. Metrics, in plain words
# * **accuracy**: share of correct Yes/No calls. Easy to read, but misleading
#   when most markets resolve No (book ch. 3).
# * **ROC AUC**: pick one Yes market and one No market at random; how often
#   does the model give the Yes market the higher probability? 0.5 = coin flip.
# * **log loss** and **Brier score**: grade the *probabilities*, not just the
#   calls. Saying 99% and being wrong is punished hard. Lower is better.
#   These matter most here, because a market price IS a probability.

# %%
def report(name, y_true, prob_yes):
    print(
        f"{name:>22}: acc={accuracy_score(y_true, prob_yes >= 0.5):.3f}  "
        f"auc={roc_auc_score(y_true, prob_yes):.3f}  "
        f"logloss={log_loss(y_true, np.clip(prob_yes, 1e-6, 1 - 1e-6)):.4f}  "
        f"brier={brier_score_loss(y_true, prob_yes):.4f}"
    )

# %% [markdown]
# ## 3b. Baselines: the numbers to beat
# 1. "base rate": give every market the same probability, the share of Yes
#    in the training set: np.full(len(y_test), y_train.mean())
# 2. "trust the market": prob_yes = X_test["price_now"].
# Baseline 2 is strong. Markets are good forecasters, so do not be discouraged
# if you only beat it by a little. Any honest improvement is a real result.

# %%
# TODO: report("base rate", ...) and report("market price", ...)


# %% [markdown]
# ## 3c. Logistic regression in a pipeline
# Build: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))
# (import StandardScaler from sklearn.preprocessing yourself).
# Fit on X_train, y_train. Probabilities: model.predict_proba(X_test)[:, 1]
# Then report it next to the baselines.
#
# Questions to answer in a comment:
#   * Does it beat "market price"? On which metric?
#   * Look at model[-1].coef_ next to FEATURES. Which features matter most?
#   * Remove "log_volume" (possible leakage, see pm/features.py). What changes?
#   * Try HORIZON_DAYS = 1 and 30. Is the market easier or harder to beat far from the close?

# %%
# TODO
