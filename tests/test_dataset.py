"""Checks for market/data/dataset.py. Run: pytest tests/test_dataset.py -v

The sample markets below are trimmed copies of real Gamma API responses
(fetched Dec 2026), so they reflect the true shape of the data.
"""

import pandas as pd
import pytest

from market.data.dataset import history_to_frame, is_clean_binary, markets_to_frame, parse_label

CARTI = {  # resolved Yes in March, even though endDate was June 1
    "id": "523341",
    "question": "Will Playboi Carti release “I AM MUSIC” by June 1?",
    "outcomes": '["Yes", "No"]',
    "outcomePrices": '["1", "0"]',
    "volumeNum": 352479.489775,
    "negRisk": False,
    "createdAt": "2025-02-13T19:15:04.322737Z",
    "endDate": "2025-06-01T12:00:00Z",
    "closedTime": "2025-03-14 13:53:31+00",
    "clobTokenIds": '["32568536689128757182164460963831731143560169689042558894589724939818193800637", "30938412996192982452474355663257720581238757247432483228843822411423160686036"]',
}
POLAND = {  # one option of a multi-option event (negRisk), resolved No
    "id": "545721",
    "question": "Will Rafał Trzaskowski win by over 12%?",
    "outcomes": '["Yes", "No"]',
    "outcomePrices": '["0", "1"]',
    "volumeNum": 1558103.109292,
    "negRisk": True,
    "createdAt": "2025-05-19T17:02:15.152919Z",
    "endDate": "2025-06-01T12:00:00Z",
    "closedTime": "2025-06-02 11:17:36+00",
    "clobTokenIds": '["114456060277062162966345055839394013317633047624720137906366243050275986714309", "63845820388019077203538130501126907947375315493845967684623878710599063123474"]',
}
SPORTS = {**CARTI, "id": "1", "outcomes": '["Broncos", "Jets"]'}
FIFTY = {**CARTI, "id": "2", "outcomePrices": '["0.5", "0.5"]'}
TINY = {**CARTI, "id": "3", "volumeNum": 120.0}
LIVE = {**CARTI, "id": "4", "outcomePrices": '["0.625", "0.375"]'}


@pytest.mark.parametrize(
    "prices, expected",
    [('["1", "0"]', 1), ('["0", "1"]', 0), ('["0.5", "0.5"]', None), ('["0.62", "0.38"]', None)],
)
def test_parse_label(prices, expected):
    assert parse_label(prices) == expected


def test_is_clean_binary_keeps_good_markets():
    assert is_clean_binary(CARTI)
    assert is_clean_binary(POLAND)


@pytest.mark.parametrize("market", [SPORTS, FIFTY, TINY, LIVE], ids=["sports", "fifty-fifty", "tiny", "live"])
def test_is_clean_binary_drops_bad_markets(market):
    assert not is_clean_binary(market)


def test_markets_to_frame():
    df = markets_to_frame([CARTI, POLAND])
    expected_cols = {"id", "question", "yes_token", "label", "volume", "neg_risk", "created_at", "closed_at"}
    assert expected_cols <= set(df.columns), f"missing: {expected_cols - set(df.columns)}"
    assert len(df) == 2
    assert df["label"].tolist() == [1, 0]
    assert df.loc[0, "yes_token"].startswith("325685366891")
    assert str(df["closed_at"].dt.tz) == "UTC"
    # Carti closed in March, long before its June endDate:
    assert df.loc[0, "closed_at"] < pd.Timestamp("2025-04-01", tz="UTC")


def test_history_to_frame():
    points = [  # real shape from data-api /v2/prices-history, deliberately out of order
        {"timestamp": 1704499200, "price": 0.405, "resolution_seconds": 86400},
        {"timestamp": 1704412800, "price": 0.5, "resolution_seconds": 86400},
    ]
    df = history_to_frame(points)
    assert list(df.columns) == ["ts", "price"]
    assert df["price"].tolist() == [0.5, 0.405], "should be sorted oldest first"
    assert df["ts"].iloc[0] == pd.Timestamp("2024-01-05", tz="UTC")


def test_history_to_frame_empty():
    df = history_to_frame([])
    assert list(df.columns) == ["ts", "price"] and len(df) == 0
