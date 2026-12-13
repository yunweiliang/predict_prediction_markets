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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pm import api 
from pm.dataset import is_clean_binary, markets_to_frame

DATA = Path(__file__).resolve().parents[1] / "data"
HISTORY_DIR = DATA / "history"
HISTORY_DIR.mkdir(parents=True, exist_ok=True) 

MAX_MARKETS = 1_000 
FILTERS = dict(
    closed=True,
    volume_num_min=10_000,
    end_date_min="2025-01-01T00:00:00Z",
    order="endDate",
    ascending=True,
)

# %% Page through markets

all_markets: list[dict] = [] 
offset = 0 
while len(all_markets) < MAX_MARKETS:
    page = api.fetch_markets_page(offset=offset, **FILTERS)
    if not page: 
        break
    all_markets.extend(page)
    offseet += len(page) 
    print(offset, "markets so far")
all_markets = all_markets[:MAX_MARKETS]
print(f"downloaded {len(all_markets)} markets")

# %% filter only clean binary markets or multiclass where neg risk = 1
clean = [m for m in all_markets if is_clean_binary(m)]
markets = markets_to_frame(clean) 
print(f"kept {len(clean)} binary markets of {len(all_markets)}")
print(markets.head())

# %% download price histories with cache 
for row in markets.itertuples():
    path = HISTORY_DIR / f"{row.id}.json"
    if path.exists():
        continue 
    try:
        points = api.fetch_price_history(row.yes_token)
        path.write_text(json.dumps(points))
    except Exception as e:
        print(f"market {row.id} failed: {e}")
        continue 

# %% Save markets table 
markets.to_parquet(DATA / "markets.parquet") 
print("saved", len(markets), "markets to", DATA / "markets.parquet")

