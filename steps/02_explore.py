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

from pm.features import snapshot_features 

DATA = Path(__file__).resolve().parents[1] / "data"
markets = pd.read_parquet(DATA / "markets.parquet")

# %% Base rate 
base_rate = markets["label"].mean() 
print(f"Yes rate: {base_rate:.1%}")
print(f"always-No accuracy: {1 - base_rate:.1%}") # target for training to beat this prediction


# %% Plot few price histories 
sample = pd.concat([
    markets[markets["label"] == 1].head(2),
    markets[markets["label"] == 0].head(2),
])

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, row in zip(axes.ravel(), sample.itertuples()):
    path = DATA / "history" / f"{row.id}.json"
    hist = history_to_frame(json.loads(path.read_text()))
    ax.plot(hist["ts"], hist["price"])
    ax.axvline(row.closed_at, color="red", linestyle="--")
    ax.set_title(f"{row.question[:45]} (label={row.label})", fontsize=9)
plt.tight_layout() 
plt.show() 

# %% Calibration plot 
rows = []
for row in markets.itertuples():
    path = DATA / "history" /f"{row.id}.json"
    if not path.exists():
        continue 
    hist = history_to_frame(json.loads(path.read_text()))
    feats = snapshot_features(hist, row.closed_at - pd.Timedelta(days=7))
    if feats is None:
        continue 
    rows.append({"price": feats["price_now"], "label": row.label})

cal = pd.DataFrame(rows)
cal["bucket"] = pd.cut(cal["price"], bins=[i / 10 for i in range(11)], include_lowest=True)
summary = cal.groupby("bucket", observed=True).agg(
    price=("price", "mean"), yes_rate=("label", "mean"), n=("label", "size")
)
print(summary)

plt.plot([0, 1], [0, 1], "--", color="gray", label="perfectly calibrated")
plt.plot(summary["price"], summary["yes_rate"], "o-", label="actual")
plt.xlabel("price 7 days before close")
plt.ylabel("fraction resolved Yes")
plt.legend() 
plt.show()