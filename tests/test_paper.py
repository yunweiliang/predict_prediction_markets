"""Tests for pm/paper.py and the parts of pm/live.py that don't need the internet.

These are already green: paper.py and live.py are written for you.
"""

import pandas as pd
import pytest

from pm import live, paper


def test_decide_bet_uses_threshold_both_ways():
    assert paper.decide_bet(0.65, 0.60, threshold=0.05) == "YES"   # exactly 5 points above
    assert paper.decide_bet(0.55, 0.60, threshold=0.05) == "NO"    # exactly 5 points below
    assert paper.decide_bet(0.63, 0.60, threshold=0.05) == ""      # too close to call
    assert paper.decide_bet(0.63, 0.60, threshold=0.02) == "YES"   # smaller threshold bets more


def test_bet_profit_yes_and_no():
    # $10 on Yes at 25 cents buys 40 shares, worth $40 if Yes wins.
    assert paper.bet_profit("YES", 10, 0.25, outcome=1) == pytest.approx(30)
    assert paper.bet_profit("YES", 10, 0.25, outcome=0) == -10
    # $10 on No when Yes is at 75 cents: No costs 25 cents.
    assert paper.bet_profit("NO", 10, 0.75, outcome=0) == pytest.approx(30)
    assert paper.bet_profit("NO", 10, 0.75, outcome=1) == -10
    assert paper.bet_profit("", 0, 0.5, outcome=1) == 0


def _row(market_id, logged_at, model_prob, market_price, bet_side, stake=10.0):
    return {
        "logged_at": logged_at, "market_id": market_id, "question": "q?", "end_date": "",
        "market_price": market_price, "model_prob": model_prob, "model_name": "m",
        "threshold": 0.05, "bet_side": bet_side, "stake": stake if bet_side else 0.0,
    }


def test_log_is_append_only(tmp_path):
    path = tmp_path / "log.csv"
    assert paper.read_log(path).empty
    paper.append_to_log(path, [_row("1", "2026-12-13T10:00:00+00:00", 0.7, 0.6, "YES")])
    paper.append_to_log(path, [_row("2", "2026-12-13T10:00:00+00:00", 0.5, 0.5, "")])
    log = paper.read_log(path)
    assert list(log["market_id"]) == ["1", "2"]
    assert list(log["bet_side"]) == ["YES", ""]
    assert paper.already_logged_today(log, "1", "2026-12-13")
    assert not paper.already_logged_today(log, "1", "2026-12-14")


def test_score_and_summary():
    log = pd.DataFrame([
        _row("1", "2026-12-01", 0.70, 0.60, "YES"),  # resolves Yes: bet wins
        _row("2", "2026-12-01", 0.20, 0.30, "NO"),   # resolves Yes: bet loses
        _row("3", "2026-12-01", 0.50, 0.50, ""),     # still open
    ])
    scored = paper.score_resolved(log, {"1": 1, "2": 1})
    assert len(scored) == 2
    s = paper.summary(scored)
    assert s["model_brier"] == pytest.approx(((0.7 - 1) ** 2 + (0.2 - 1) ** 2) / 2)
    assert s["market_brier"] == pytest.approx(((0.6 - 1) ** 2 + (0.3 - 1) ** 2) / 2)
    assert s["total_profit"] == pytest.approx(10 / 0.6 - 10 - 10)
    assert s["n_bets"] == 2


def test_parse_open_market_keeps_only_yes_no():
    good = {"id": 5, "question": "Will it rain?", "outcomes": '["Yes", "No"]',
            "outcomePrices": '["0.42", "0.58"]', "clobTokenIds": '["tokYes", "tokNo"]',
            "volumeNum": 20000, "endDate": "2026-12-31T00:00:00Z", "slug": "rain"}
    parsed = live.parse_open_market(good)
    assert parsed["id"] == "5" and parsed["market_price"] == 0.42 and parsed["yes_token"] == "tokYes"
    sports = dict(good, outcomes='["Lakers", "Celtics"]')
    assert live.parse_open_market(sports) is None


def test_placeholder_model_copies_market_price():
    markets = pd.DataFrame({"id": ["1", "2"], "market_price": [0.3, 0.8]})
    probs = live.predict(None, markets, {}, horizon_days=7)
    assert list(probs) == [0.3, 0.8]
