# %% [markdown]
# # Step 4: Trees, forests, boosting and honest tuning
# Book: ch. 6 (decision trees), ch. 7 (random forests, gradient boosting),
# ch. 2 (cross-validation and GridSearchCV).
#
# Copy the data-loading cell from steps/03_train.py to the top of this file
# (or, better practice: move it into a function `load_table()` in pm/features.py
# and import it in both places).

# %%
# TODO: load table, train/test split, FEATURES, report() (same as step 3)


# %% [markdown]
# ## 4a. Random forest
# from sklearn.ensemble import RandomForestClassifier
# Trees don't need scaling, but they do need no missing values:
#   make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=300, min_samples_leaf=20, random_state=42))
# Report it. Then look at model[-1].feature_importances_.

# %%
# TODO


# %% [markdown]
# ## 4b. Gradient boosting
# Try sklearn's HistGradientBoostingClassifier first (handles NaN by itself, no imputer needed).
# Then, optionally, XGBoost (`pip install xgboost`, XGBClassifier) which the
# book shows at the end of ch. 7. Compare all models in one table.

# %%
# TODO


# %% [markdown]
# ## 4c. Tune with time-aware cross-validation
# GridSearchCV's default CV shuffles time, which leaks the future (see
# time_based_split). Use cv=TimeSeriesSplit(n_splits=5) on train sorted by
# closed_at, and scoring="neg_log_loss".
# Tune 2-3 hyperparameters only (e.g. max_depth, learning_rate, min_samples_leaf).
# Touch the test set ONCE, at the very end, with the best model.

# %%
# TODO


# %% [markdown]
# ## 4d. Calibration curve (book ch. 3 doesn't cover it, sklearn does)
# from sklearn.calibration import CalibrationDisplay
# CalibrationDisplay.from_predictions(y_test, prob, n_bins=10) for the market
# price and for your best model, on the same axes. Which is closer to the diagonal?
