

# %% 
import json 
import sys 
from pathlib import Path 

import numpy as np 
import pandas as pd 
from sklearn.compose import ColumnTransformer 
from sklearn.impute import SimpletImputer 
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

# %% Load data 
markets = pd.read_parquet(DATA / "markets.parquet")

histories = {}
for path in (DATA / "history").gllob("*.json"):
    histories[path.stem] = history_to_frame(json.loads(path.read_text()))

print(len(markets), "markets,", len(histories), "histories")


# %% Feature table and split 
table = build_feature_table(markets, histories, horizon_days=HORIZON_DAYS)
train, test = time_based_split(table, "closed_at", test_frac=TEST_SPLIT_FRAC)
print(len(train), "train rows", len(test), "test rows")

FEATURES = [
    "price_now", "change_1d", "change_7d", "volatility_7d",
    "age_days", "log_volume", "neg_risk", "q_len", "q_has_number",
]
X_train, y_train = train[FEATURES], train["label"]
X_test, y_test = test[FEATURES], test["label"]


# %% Metrics helper 
def report(name, y_true, prob_yes):
    print(
        f"{name:>22}: acc={accuracy_score(y_true, prob_yes >= 0.5): .3f}    "
        f"auc={roc_auc_score(y_true, prob_yes):.3f} "
        f"logloss={log_loss(y_true, np.clip(prob_yes, 1e-6, 1 - 1e-6)):.4f} "
        f"brier={brier_score_loss(y_true, prob_yes):.4f}"
    )


# %% Baselines 
report("base rate", y_test, np.full(len(y_test), y_train.mean()))
report("market price", y_test, X_test["price_now"])


# %% [markdown]
# ## 3c. Logistic regression in a pipeline
# Imputer -> scaler -> logistic regression. Fit on train, report on test next
# to the baselines.
#
# Questions to answer in a comment:
#   * Does it beat "market price"? On which metric?
#   * Look at the coefficients next to FEATURES. Which features matter most?
#   * Remove "log_volume" (possible leakage, see pm/features.py). What changes?
#   * Try HORIZON_DAYS = 1 and 30. Is the market easier or harder to beat far from the close?

# %%
# TODO
