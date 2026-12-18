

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
from sklearn.preprocessing import StandardScaler 

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from market.data.dataset import history_to_frame 
from market.features import build_feature_table, time_based_split 

DATA = Path(__file__).resolve().parents[1] / "data"
HORIZON_DAYS = 7 
TEST_SPLIT_FRAC = 0.2

# %% Load data 
markets = pd.read_parquet(DATA / "markets.parquet")

histories = {}
for path in (DATA / "history").glob("*.json"):
    histories[path.stem] = history_to_frame(json.loads(path.read_text()))

print(len(markets), "markets,", len(histories), "histories")


# %% Feature table and split 
table = build_feature_table(markets, histories, horizon_days=HORIZON_DAYS)
train, test = time_based_split(table, "closed_at", test_frac=TEST_SPLIT_FRAC)
print(len(train), "train rows", len(test), "test rows")

FEATURES = [
    "price_now", "change_1d", "change_7d", "volatility_7d",
    "age_days", "neg_risk", "q_len", "q_has_number",
]
X_train, y_train = train[FEATURES], train["label"]
X_test, y_test = test[FEATURES], test["label"]


# %% Metrics helper 
def report(name, y_true, prob_yes):
    print(
        f"{name:>22}: acc={accuracy_score(y_true, prob_yes >= 0.5):.3f}  "
        f"auc={roc_auc_score(y_true, prob_yes):.3f} "
        f"logloss={log_loss(y_true, np.clip(prob_yes, 1e-6, 1 - 1e-6)):.4f} "
        f"brier={brier_score_loss(y_true, prob_yes):.4f}"
    )


# %% Baselines 
report("base rate", y_test, np.full(len(y_test), y_train.mean()))
report("market price", y_test, X_test["price_now"])


# %% Logistic regression
model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000),
)
model.fit(X_train, y_train)
prob_lr = model.predict_proba(X_test)[:, 1]
report("logistic regression", y_test, prob_lr)


import joblib 
MODEL_DIR = DATA.parent / "artifacts" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_DIR / "model.joblib")