# %% [markdown]
# # Step 1: Collect resolved Polymarket markets and their price histories
# Book: Hands-On ML ch. 2, "Get the Data".
#
# Run from the project folder:  `python steps/01_collect.py`
# (or open it in VS Code and run cell by cell with "Run Cell").
#
# Output:
#   data/markets.parquet           one row per clean resolved market
#   data/history/<market_id>.json  raw price history, one file per market (a cache)
#
# The cache matters: if the script stops halfway, re-running it skips markets
# already downloaded. Never re-download what you already have; it is kinder to
# the API and faster for you.

# %%
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets us import pm/

from pm import api
from pm.dataset import is_clean_binary, markets_to_frame

DATA = Path(__file__).resolve().parents[1] / "data"
HISTORY_DIR = DATA / "history"
HISTORY_DIR.mkdir(parents=True, exist_ok=True)

# Start small! 1,000 raw markets is plenty to get the whole pipeline working.
# Once everything runs end to end, raise it to 10_000 or more.
MAX_MARKETS = 1_000
FILTERS = dict(
    closed=True,
    volume_num_min=10_000,
    end_date_min="2025-01-01T00:00:00Z",
    order="endDate",
    ascending=True,
)

# %% [markdown]
# ## 1a. Page through the markets
# `api.fetch_markets_page(offset=..., **FILTERS)` returns at most 100 markets.
# Write a loop that keeps asking for the next page until either:
#   * a page comes back empty (no more markets), or
#   * you have collected MAX_MARKETS markets.
#
# Hints:
#   * start with `offset = 0` and `all_markets = []`
#   * after each page: `all_markets.extend(page)` and `offset += len(page)`
#   * print progress so you can see it working, e.g. print(offset, "markets so far")

# %%
all_markets: list[dict] = []
# TODO: write the pagination loop here


print(f"downloaded {len(all_markets)} markets")

# %% [markdown]
# ## 1b. Keep only clean Yes/No markets
# Use `is_clean_binary` (you wrote it in pm/dataset.py) in a list comprehension,
# then `markets_to_frame` to get a DataFrame.
#
# Before moving on, look at the numbers: how many markets did the filter drop,
# and why? Try counting each reason separately. Understanding what you threw
# away is part of the job.

# %%
clean: list[dict] = []  # TODO
markets = None  # TODO: markets_to_frame(clean)

print(f"kept {len(clean)} of {len(all_markets)}")
print(markets.head())

# %% [markdown]
# ## 1c. Download a price history for each market's "Yes" token, with a cache
# For each row in `markets`:
#   * path = HISTORY_DIR / f"{row.id}.json"
#   * if path.exists(): skip it (already downloaded)
#   * else: points = api.fetch_price_history(row.yes_token)
#           path.write_text(json.dumps(points))
#
# 1,000 markets takes about 4 minutes because of the polite pause in api.py.
# Wrap the loop body in try/except so one bad market does not kill the run;
# print the id and the error, then `continue`.

# %%
# TODO: the download loop


# %%
markets.to_parquet(DATA / "markets.parquet")
print("saved", len(markets), "markets to", DATA / "markets.parquet")
