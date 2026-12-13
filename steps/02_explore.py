# %% [markdown]
# # Step 2: Look at the data before modelling it
# Book: Hands-On ML ch. 2, "Explore and Visualize the Data to Gain Insights".
#
# The goal of this step is questions, not code. Write your answers as comments.

# %%
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pm.dataset import history_to_frame

DATA = Path(__file__).resolve().parents[1] / "data"
markets = pd.read_parquet(DATA / "markets.parquet")
markets.info()

# %% [markdown]
# ## 2a. Base rate
# What fraction of markets resolved Yes? (`markets["label"].mean()`)
# A model that always says "No" gets accuracy = 1 - that number. Every model
# you build later must beat this, or it learned nothing. (Book ch. 3 makes the
# same point with the "never 5" classifier on MNIST.)

# %%
# TODO


# %% [markdown]
# ## 2b. Plot a few price histories
# Pick 4 markets (2 that resolved Yes, 2 No). Load each one with
# history_to_frame(json.loads((DATA / "history" / f"{id}.json").read_text()))
# and plot price against ts. Mark closed_at with plt.axvline.
# What do prices do in the last few days before closing?

# %%
# TODO


# %% [markdown]
# ## 2c. The key chart: is the market price "honest"? (a calibration plot)
# For each market, take the price 7 days before closed_at. Group markets into
# buckets by that price (0-10%, 10-20%, ..., 90-100%) with pd.cut. For each
# bucket, compute the fraction that actually resolved Yes.
#
# Plot bucket middle (x) against actual Yes rate (y), plus the diagonal y = x.
#   * Points ON the diagonal: the price is a well-calibrated probability.
#   * Points off it: the market is systematically wrong there, and that is
#     exactly the gap a model could learn.
# Known effect to look for: the "favorite-longshot bias" (cheap long shots
# win less often than their price suggests).
#
# Tip: once you've written pm/features.py, snapshot_features() gives you the
# price 7 days before close.

# %%
# TODO
