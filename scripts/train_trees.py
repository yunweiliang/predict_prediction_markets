

# %% 
import json 
import sys 
from pathlib import Path 

import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
from sklearn.calibration import CalibrationDisplay 
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer 
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score 
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit 
from sklearn.pipeline import make_pipeline 

sys.path.insert(0, str(Path(__file__).resolve().parents[1])) 
from market.data.dataset import history_to_frame 
from market.features import build_feature_table, time_based_split

DATA = Path(__file__).resolve().parents[1] / "data" 
HORIZON_DAYS = 7 
TEST_SPLIT_FRAC = 0.2 

markets = pd.read_parquet(DATA / "markets.parquet") 
histories = {
    p.stem: history_to_frame(json.loads(p.read_text()))
    for p in (DATA / "history").glob("*.json")
}

table = build_feature_table(markets, histories, horizon_days=HORIZON_DAYS)
train, test = time_based_split(table, "closed_at", test_frac=TEST_SPLIT_FRAC) 

FEATURES = [
    "price_now", "change_1d", "change_7d", "volatility_7d",
    "age_days", "neg_risk", "q_len", "q_has_number",
]
X_train, y_train = train[FEATURES], train["label"]
X_test, y_test = test[FEATURES], test["label"]

def report(name, y_true, prob_yes):
    print(
        f"{name:>22}: acc={accuracy_score(y_true, prob_yes >= 0.5):.3f}  "
        f"auc={roc_auc_score(y_true, prob_yes):.3f} "
        f"logloss={log_loss(y_true, np.clip(prob_yes, 1e-6, 1 - 1e-6)):.4f} "
        f"brier={brier_score_loss(y_true, prob_yes):.4f}"
    )


report("base rate", y_test, np.full(len(y_test), y_train.mean()))
report("market price", y_test, X_test["price_now"])


# %% 
rf = make_pipeline(
    SimpleImputer(strategy="median"),
    RandomForestClassifier(n_estimators=300, min_samples_leaf=20, random_state=42),
)
rf.fit(X_train, y_train)
prob_rf = rf.predict_proba(X_test)[:, 1]
report("random forest", y_test, prob_rf)

importances = pd.Series(rf[-1].feature_importances_, index=FEATURES)
print(importances.sort_values(ascending=False).round(3))

# %% Gradient Boosting 

hgb = HistGradientBoostingClassifier(random_state=42) 
hgb.fit(X_train, y_train) 
prob_hgb = hgb.predict_proba(X_test)[:, 1]
report("hist gradient boosting", y_test, prob_hgb)

print("\n--- comparison ---")
report("market price", y_test, X_test["price_now"])
report("random forest", y_test, prob_rf)
report("hist grad boosting", y_test, prob_hgb) 

# %% Tuned, time-aware cross-validation
train_sorted = train.sort_values("closed_at")
Xs, ys = train_sorted[FEATURES], train_sorted["label"]

param_grid = {
    "max_depth": [2, 3, 5],
    "learning_rate": [0.03, 0.1],
    "min_samples_leaf": [20, 50],
}
search = GridSearchCV(
    HistGradientBoostingClassifier(random_state=42),
    param_grid, 
    cv=TimeSeriesSplit(n_splits=5),
    scoring="neg_log_loss",
    n_jobs=-1,
)
search.fit(Xs, ys)
print("best params:", search.best_params_) 
print("best cv logloss:", -search.best_score_)

best = search.best_estimator_
prob_best = best.predict_proba(X_test)[:, 1]
report("tuned gradient boosting:", y_test, prob_best)


# %% Calibration curve
fig, ax = plt.subplots(figsize=(6, 6))
CalibrationDisplay.from_predictions(y_test, X_test["price_now"], n_bins=10, name="market price", ax=ax) 
CalibrationDisplay.from_predictions(y_test, prob_best, n_bins=10, name="tuned hist graident boosting", ax=ax) 
CalibrationDisplay.from_predictions(y_test, prob_rf, n_bins=10, name="random forest", ax=ax)
ax.set_title("Calibration")
plt.show() 

# %% Save the tuned model for the dashboard (market/serve/live.py loads artifacts/models/model.joblib)
import joblib

MODEL_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "models"
MODEL_DIR.mkdir(exist_ok=True)
joblib.dump(best, MODEL_DIR / "model.joblib")
print("saved", MODEL_DIR / "model.joblib")
