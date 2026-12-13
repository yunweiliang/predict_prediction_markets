# %% [markdown]
# # Step 4: Trees, forests, boosting and tuning
#
# Reuse the data loading from steps/03_train.py. A cleaner option is to move it
# into a `load_table()` function in pm/features.py and import it in both places.

# %%
# TODO: load table, train/test split, FEATURES, report() (same as step 3)


# %% [markdown]
# ## 4a. Random forest
# from sklearn.ensemble import RandomForestClassifier
# Trees don't need scaling, but they do need no missing values:
#   make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=300, min_samples_leaf=20, random_state=42))
# Report it, then inspect model[-1].feature_importances_.

# %%
# TODO


# %% [markdown]
# ## 4b. Gradient boosting
# Start with sklearn's HistGradientBoostingClassifier (handles NaN by itself, no
# imputer needed). Optionally add XGBoost (`pip install xgboost`, XGBClassifier).
# Compare all models in one table.

# %%
# TODO


# %% [markdown]
# ## 4c. Tune with time-aware cross-validation
# GridSearchCV's default CV shuffles time, which leaks the future (see
# time_based_split). Use cv=TimeSeriesSplit(n_splits=5) on train sorted by
# closed_at, and scoring="neg_log_loss".
# Tune 2-3 hyperparameters only (e.g. max_depth, learning_rate, min_samples_leaf).
# Evaluate on the test set once, at the end, with the best model.

# %%
# TODO


# %% [markdown]
# ## 4d. Calibration curve
# from sklearn.calibration import CalibrationDisplay
# CalibrationDisplay.from_predictions(y_test, prob, n_bins=10) for the market
# price and for the best model, on the same axes. Which is closer to the diagonal?

# %%
# TODO
