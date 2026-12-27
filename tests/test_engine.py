import math

import pytest

import ai_engine
from ai_engine import TEST_DAYS


def crash_prices_from(prices, day):
    """Copy of the prices where everything from `day` on is completely different."""
    changed = prices.copy()
    columns = ["Close", "High", "Low", "Open"]
    changed.loc[changed.index[day:], columns] = changed[columns].iloc[day:] * 0.3
    return changed


# ---------- the AI can't see the future ----------


@pytest.mark.parametrize("day", [0, 1, 20, 21, 250])
def test_changing_the_future_does_not_change_past_decisions(prices, day):
    settings = ai_engine.default_settings()
    start = len(prices) - TEST_DAYS
    changed = crash_prices_from(prices, start + day)

    results = []
    for data in (prices, changed):
        df = ai_engine.add_indicators(data.copy())
        walk = ai_engine.walk_forward(df, len(df) - TEST_DAYS, len(df), settings)
        results.append(walk["probs"])

    assert results[0][:day] == results[1][:day]
    assert results[0][day:] != results[1][day:]


def test_training_stops_before_answers_that_are_not_known_yet(prices, monkeypatch):
    """A day's answer is the price 5 days later, so the newest 5 days can't be trained on."""
    settings = ai_engine.default_settings()
    df = ai_engine.add_indicators(prices)
    start = len(df) - TEST_DAYS
    last_training_days = []
    train_model = ai_engine.train_model

    def spy(train, settings):
        last_training_days.append(len(train) - 1)
        return train_model(train, settings)

    monkeypatch.setattr(ai_engine, "train_model", spy)
    ai_engine.walk_forward(df, start, len(df), settings)

    block_starts = range(start, len(df), ai_engine.RETRAIN_EVERY)
    assert len(last_training_days) == len(block_starts)
    for last_day, block_start in zip(last_training_days, block_starts, strict=True):
        assert last_day + settings["lookahead"] < block_start


def test_stopping_point_search_ignores_the_test_period(prices):
    changed = crash_prices_from(prices, len(prices) - TEST_DAYS)
    searches = []
    for data in (prices, changed):
        df = ai_engine.add_indicators(data.copy())
        settings = ai_engine.default_settings()
        searches.append(ai_engine.find_stopping_point(df, len(df) - TEST_DAYS, settings))

    assert searches[0]["rows"] == searches[1]["rows"]


# ---------- the math, checked against numbers worked out by hand ----------


def test_backtest_trades_on_yesterdays_signal():
    returns = [0.50, 0.10, -0.20, 0.10]
    signals = [True, False, True, True]
    results = ai_engine.run_backtest(returns, signals)

    # day 1: in cash, day 2: holds (+10%), day 3: in cash (skips the -20%), day 4: holds (+10%)
    assert results["values"] == pytest.approx([10000, 11000, 11000, 12100])
    assert results["trades"] == 3
    assert results["days_held"] == 2


def test_max_drawdown():
    assert ai_engine.max_drawdown([100, 120, 90, 130, 117]) == 25.0


def test_accuracy_skips_days_with_no_answer_yet():
    signals = [True, True, False, False]
    future = [0.02, -0.01, -0.03, math.nan]
    accuracy, always_up = ai_engine.accuracy(signals, future)
    assert accuracy == 66.7
    assert always_up == 33.3


def test_overfit_note():
    assert ai_engine.overfit_note(60.8, 50.7)[1].startswith("Overfitting")
    assert ai_engine.overfit_note(55.0, 52.0)[1].startswith("Not overfitting")


def test_training_accuracy_uses_the_buy_line(prices):
    """With a 100% buy line the AI never buys, so it's only right on days that didn't go up."""
    df = ai_engine.add_indicators(prices)
    settings = ai_engine.default_settings()
    settings["threshold"] = 1.0
    start = len(df) - ai_engine.RETRAIN_EVERY
    walk = ai_engine.walk_forward(df, start, len(df), settings)

    train = df.iloc[: start - settings["lookahead"]]
    not_up = (train["Future_Return"] <= 0).mean() * 100
    assert walk["train_accuracy"] == round(not_up, 1)


# ---------- whole runs ----------


def test_full_run(fake_yahoo):
    result = ai_engine.run_test(" aapl ")
    assert result["ticker"] == "AAPL"
    assert len(result["test"]) == TEST_DAYS
    assert len(result["ai"]["values"]) == TEST_DAYS
    assert result["buyhold"]["days_held"] == TEST_DAYS - 1


def test_auto_pick_does_not_change_the_settings_it_was_given(fake_yahoo):
    settings = ai_engine.default_settings()
    settings["auto_depth"] = True
    result = ai_engine.run_test("AAPL", settings)
    assert result["search"]["val_end"] < result["test_start"]
    assert settings["max_depth"] == ai_engine.default_settings()["max_depth"]


@pytest.mark.parametrize("ticker, problem", [("BAD", "no data"), ("NEW", "not enough history")])
def test_tickers_that_cannot_be_tested(fake_yahoo, ticker, problem):
    assert problem in ai_engine.run_test(ticker)["error"]
