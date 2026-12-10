import os
import sys
from datetime import date

import matplotlib
import pandas as pd
import yfinance as yf

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, export_text

START_MONEY = 10000
TEST_DAYS = 504  # about 2 years of trading days, never seen in training
LOOKAHEAD = 5  # AI predicts: is the price higher 5 trading days from now?
RETRAIN_EVERY = (
    21  # AI relearns about once a month (21 trading days), using all days seen so far
)
N_TREES = 100  # number of trees that vote in the random forest
MIN_DAYS_PER_RULE = 100  # each rule must be based on at least 100 days, so it can't memorize a few lucky days
FEATURES = ["RSI14", "Volatility20", "Volume_Ratio", "Price_Change_20d", "Trend"]
ALGORITHMS = ["Decision tree", "Random forest"]

# downloads already done this run, so trading_bot_app.py can rerun with new settings without waiting
downloaded = {}
# the date each ticker in downloaded was fetched from Yahoo Finance (like "2026-12-10")
download_dates = {}


# the AI settings used when none are given (same as the original decision tree)
# trading_bot_app.py changes these from the settings panel
def default_settings():
    settings = {}
    settings["algorithm"] = "Decision tree"
    settings["max_depth"] = 3
    settings["lookahead"] = LOOKAHEAD
    settings["threshold"] = 0.5
    settings["features"] = FEATURES
    return settings


# downloads 10 years of daily prices for one stock from Yahoo Finance
# returns a table (Open, High, Low, Close, Volume), or None if the ticker has no data
def download_data(ticker):
    if ticker in downloaded:
        return downloaded[ticker].copy()
    df = yf.download(
        ticker, period="10y", interval="1d", auto_adjust=True, progress=False
    )
    if len(df) == 0:
        return None
    df.columns = df.columns.get_level_values(0)
    downloaded[ticker] = df
    download_dates[ticker] = str(date.today())
    return df.copy()


# adds the indicator columns the AI looks at (RSI, volatility, volume, trend, etc.)
# plus Future_Return, the actual price change lookahead days later that the AI learns to predict
def add_indicators(df, lookahead=LOOKAHEAD):
    # 20 & 50 day simple moving average
    df["SMA20"] = df["Close"].rolling(20).mean()
    df["SMA50"] = df["Close"].rolling(50).mean()

    # daily return (decimal, 0.01 = 1%)
    df["Daily_Return"] = df["Close"].pct_change()

    df["Volatility20"] = df["Daily_Return"].rolling(20).std()
    df["Volume_Avg20"] = df["Volume"].rolling(20).mean()
    df["Volume_Ratio"] = df["Volume"] / df["Volume_Avg20"]
    df["Price_Change_20d"] = df["Close"].pct_change(20)

    # RSI (14 day)
    change = df["Close"].diff()
    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss
    df["RSI14"] = 100 - 100 / (1 + rs)

    # gap between SMA20 and SMA50 as a fraction (works for any price level)
    df["Trend"] = df["SMA20"] / df["SMA50"] - 1

    df = df.dropna()

    # answer the AI learns from; added after dropna so the newest rows
    # (no future price yet) are still kept for the backtest
    df["Future_Return"] = df["Close"].shift(-lookahead) / df["Close"] - 1
    return df


# builds an untrained model for the algorithm picked in settings
def make_model(settings):
    algorithm = settings["algorithm"]
    if algorithm == "Random forest":
        # many small trees that each see a random part of the data, then vote
        return RandomForestClassifier(
            n_estimators=N_TREES,
            max_depth=settings["max_depth"],
            min_samples_leaf=MIN_DAYS_PER_RULE,
            random_state=0,
        )
    # small tree so the rules stay readable and it can't memorize noise
    return DecisionTreeClassifier(
        max_depth=settings["max_depth"],
        min_samples_leaf=MIN_DAYS_PER_RULE,
        random_state=0,
    )


# trains the model on the training days only
# x = the indicators on each day, y = did the price go up lookahead days later (True/False)
def train_model(train, settings=None):
    if settings is None:
        settings = default_settings()
    x = train[settings["features"]]
    y = train["Future_Return"] > 0
    model = make_model(settings)
    model.fit(x, y)
    return model


# text explaining what the trained model learned
# decision tree: its if/else rules, random forest: how much each indicator mattered
def describe_model(model, settings):
    features = settings["features"]
    algorithm = settings["algorithm"]
    if algorithm == "Decision tree":
        return export_text(model, feature_names=features, decimals=4)

    text = "How much each indicator mattered to the forest (adds up to 100%):\n\n"
    importances = model.feature_importances_
    for i in range(len(features)):
        text += "  " + features[i] + ": " + str(round(importances[i] * 100, 1)) + "%\n"
    return text


# simulates trading START_MONEY with a list of signals (True = own the stock, False = cash)
# returns the final money, the account value each day, number of trades, days held, and max drop
def run_backtest(returns, signals):
    money = START_MONEY
    values = []
    holding = False
    trades = 0
    days_held = 0

    for i in range(len(returns)):
        # use yesterday's signal (today's isn't known until close)
        if i == 0:
            hold_today = False
        else:
            hold_today = signals[i - 1]

        if hold_today != holding:
            trades += 1
            holding = hold_today

        if holding:
            money = money * (1 + returns[i])
            days_held += 1

        values.append(money)

    results = {}
    results["money"] = money
    results["values"] = values
    results["trades"] = trades
    results["days_held"] = days_held
    results["drawdown"] = max_drawdown(values)
    return results


# finds the biggest drop from a previous high, as a percent
# shows the worst loss you would have sat through using a strategy
def max_drawdown(values):
    peak = values[0]
    worst = 0
    for v in values:
        peak = max(peak, v)
        drop = (peak - v) / peak
        worst = max(worst, drop)
    return round(worst * 100, 1)


# turns a final money amount into percent gain or loss from START_MONEY
def percent(money):
    return round((money - START_MONEY) / START_MONEY * 100, 1)


# prints one line of results for a strategy (money, percent, max drop, trades, days held)
def print_line(name, results, total_days):
    print(
        "  "
        + name
        + ": $"
        + str(round(results["money"], 2))
        + " ("
        + str(percent(results["money"]))
        + "%)"
        + ", max drop "
        + str(results["drawdown"])
        + "%"
        + ", trades "
        + str(results["trades"])
        + ", days in market "
        + str(results["days_held"])
        + "/"
        + str(total_days)
    )


# top chart: AI, SMA rule, and buy and hold account values
# bottom chart: the delta, AI money minus buy and hold money on each day
# algorithm = which AI was used ("Decision tree" or "Random forest"), shown in the legend
# saves it to results/ai_test/<TICKER>_ai_test.png and returns the file name
def save_plot(ticker, test, ai, sma, buyhold, algorithm):
    delta = []
    for i in range(len(ai["values"])):
        delta.append(ai["values"][i] - buyhold["values"][i])

    plt.figure(figsize=(10, 8))
    plt.subplot(2, 1, 1)
    plt.plot(test.index, ai["values"], label="AI (" + algorithm + ")")
    plt.plot(test.index, sma["values"], label="SMA20 > SMA50 rule")
    plt.plot(test.index, buyhold["values"], label="Buy and hold")
    plt.title(
        ticker
        + " test period "
        + str(test.index[0].date())
        + " to "
        + str(test.index[-1].date())
        + " (AI retrained every "
        + str(RETRAIN_EVERY)
        + " days, never sees the future)"
    )
    plt.ylabel("Account value ($)")
    plt.legend()

    plt.subplot(2, 1, 2)
    plt.plot(test.index, delta, color="purple")
    plt.axhline(0, color="gray", linewidth=1)
    plt.title("AI minus buy and hold (above 0 = AI is ahead)")
    plt.ylabel("Delta ($)")
    plt.tight_layout()
    file_name = "results/ai_test/" + ticker + "_ai_test.png"
    plt.savefig(file_name)
    plt.close()
    return file_name


# runs the whole test for one stock: download, add indicators, walk through the test
# period retraining the AI every RETRAIN_EVERY days, backtest all 3 strategies,
# and check accuracy and the AI vs buy and hold delta
# settings = AI settings from default_settings() (trading_bot_app.py passes its own)
# returns a dict with everything (used by test_stock below and by trading_bot_app.py),
# or a dict with just "error" if the stock can't be tested
def run_test(ticker, settings=None):
    if settings is None:
        settings = default_settings()
    lookahead = settings["lookahead"]
    features = settings["features"]

    ticker = ticker.strip().upper()
    df = download_data(ticker)
    if df is None:
        return {"error": "no data found for " + ticker + ", check the ticker"}

    # dates of the full download, saved before add_indicators drops the first ~50 days
    data_start = df.index[0].date()
    data_end = df.index[-1].date()
    data_days = len(df)

    df = add_indicators(df, lookahead)
    if len(df) < TEST_DAYS + 500:
        return {"error": "not enough history for " + ticker + " (needs about 4+ years)"}

    test = df.iloc[-TEST_DAYS:]
    test_start = len(df) - TEST_DAYS

    # iterative learning: step through the test period one block at a time.
    # before each block the AI relearns from every day before it, so it keeps
    # learning from new data like a real bot would
    ai_signals = []
    ai_probs = []
    retrains = 0
    for block_start in range(test_start, len(df), RETRAIN_EVERY):
        # last few days before the block don't have their future answer yet, so leave them out
        train = df.iloc[: block_start - lookahead]
        model = train_model(train, settings)
        retrains += 1

        block = df.iloc[block_start : block_start + RETRAIN_EVERY]
        # column 1 = chance the price goes up
        probs = model.predict_proba(block[features])
        for i in range(len(probs)):
            ai_signals.append(probs[i][1] > settings["threshold"])
            ai_probs.append(probs[i][1])

    sma20 = test["SMA20"].tolist()
    sma50 = test["SMA50"].tolist()
    sma_signals = []
    buyhold_signals = []
    for i in range(len(test)):
        sma_signals.append(sma20[i] > sma50[i])
        buyhold_signals.append(True)

    returns = test["Daily_Return"].tolist()
    ai = run_backtest(returns, ai_signals)
    sma = run_backtest(returns, sma_signals)
    buyhold = run_backtest(returns, buyhold_signals)

    # how often the AI's up/down call was right vs always guessing "up"
    future = test["Future_Return"].tolist()
    correct = 0
    ups = 0
    counted = 0
    for i in range(len(future)):
        if pd.isna(future[i]):
            continue
        went_up = future[i] > 0
        counted += 1
        if went_up:
            ups += 1
        if ai_signals[i] == went_up:
            correct += 1
    accuracy = round(correct / counted * 100, 1)
    always_up = round(ups / counted * 100, 1)

    # delta: how far ahead (+) or behind (-) the AI finished compared to buy and hold
    delta_money = round(ai["money"] - buyhold["money"], 2)
    delta_pct = round(percent(ai["money"]) - percent(buyhold["money"]), 1)

    result = {}
    result["ticker"] = ticker
    result["df"] = df
    result["test"] = test
    result["ai"] = ai
    result["sma"] = sma
    result["buyhold"] = buyhold
    result["ai_probs"] = ai_probs
    result["retrains"] = retrains
    result["model"] = model
    result["settings"] = settings
    result["accuracy"] = accuracy
    result["always_up"] = always_up
    result["delta_money"] = delta_money
    result["delta_pct"] = delta_pct
    # where the data came from and which dates were used for what
    result["downloaded_on"] = download_dates[ticker]
    result["data_start"] = data_start
    result["data_end"] = data_end
    result["data_days"] = data_days
    # first day with every indicator filled in, the AI's training always starts here
    result["train_start"] = df.index[0].date()
    result["test_start"] = test.index[0].date()
    result["test_end"] = test.index[-1].date()
    return result


# one row of ai_summary.csv for a finished test
def summary_row(result):
    row = {}
    row["ticker"] = result["ticker"]
    row["data_start"] = result["data_start"]
    row["test_start"] = result["test_start"]
    row["test_end"] = result["test_end"]
    row["ai_pct"] = percent(result["ai"]["money"])
    row["sma_pct"] = percent(result["sma"]["money"])
    row["buyhold_pct"] = percent(result["buyhold"]["money"])
    row["ai_vs_buyhold_pct"] = result["delta_pct"]
    row["ai_vs_buyhold_money"] = result["delta_money"]
    row["ai_drawdown"] = result["ai"]["drawdown"]
    row["sma_drawdown"] = result["sma"]["drawdown"]
    row["buyhold_drawdown"] = result["buyhold"]["drawdown"]
    row["ai_trades"] = result["ai"]["trades"]
    row["ai_days_held"] = result["ai"]["days_held"]
    row["ai_accuracy"] = result["accuracy"]
    row["always_up_accuracy"] = result["always_up"]
    return row


# runs the test for one stock, then prints and saves the results
# returns a summary row for ai_summary.csv, or None if the stock can't be tested
def test_stock(ticker):
    ticker = ticker.strip().upper()
    print("Downloading " + ticker + "...")
    result = run_test(ticker)
    if "error" in result:
        print("  " + result["error"])
        print()
        return None

    df = result["df"]
    test = result["test"]
    ai = result["ai"]
    sma = result["sma"]
    buyhold = result["buyhold"]
    delta_money = result["delta_money"]

    print(
        ticker
        + " tested "
        + str(test.index[0].date())
        + " to "
        + str(test.index[-1].date())
        + ", AI retrained "
        + str(result["retrains"])
        + " times (data from "
        + str(df.index[0].date())
        + ")"
    )
    print(
        "  data: Yahoo Finance daily prices, "
        + str(result["data_start"])
        + " to "
        + str(result["data_end"])
        + " ("
        + str(result["data_days"])
        + " trading days), downloaded on "
        + result["downloaded_on"]
    )
    print_line("AI", ai, len(test))
    print_line("SMA rule", sma, len(test))
    print_line("buy and hold", buyhold, len(test))
    sign = "+"
    if delta_money < 0:
        sign = "-"
    print(
        "  AI vs buy and hold: "
        + sign
        + "$"
        + format(abs(delta_money), ".2f")
        + " ("
        + format(result["delta_pct"], "+.1f")
        + " percentage points)"
    )
    print(
        "  AI accuracy: "
        + str(result["accuracy"])
        + "% (always guessing 'up' = "
        + str(result["always_up"])
        + "%)"
    )

    rules = describe_model(result["model"], result["settings"])
    rules_file = "results/ai_rules/" + ticker + "_ai_rules.txt"
    f = open(rules_file, "w")
    f.write(rules)
    f.close()
    plot_file = save_plot(
        ticker, test, ai, sma, buyhold, result["settings"]["algorithm"]
    )
    print("  saved " + plot_file + " and " + rules_file)
    print()

    return summary_row(result)


# only runs when started as "python ai_engine.py", not when trading_bot_app.py imports this file
if __name__ == "__main__":
    os.makedirs("results/ai_test", exist_ok=True)
    os.makedirs("results/ai_rules", exist_ok=True)

    # tickers from the command line, otherwise the 3 prototype stocks
    if len(sys.argv) > 1:
        tickers = sys.argv[1:]
    else:
        tickers = ["AAPL", "MSFT", "TSLA"]

    summary = []
    for t in tickers:
        row = test_stock(t)
        if row is not None:
            summary.append(row)

    if len(summary) > 0:
        beat_sma = 0
        beat_buyhold = 0
        total_delta = 0
        for row in summary:
            if row["ai_pct"] > row["sma_pct"]:
                beat_sma += 1
            if row["ai_pct"] > row["buyhold_pct"]:
                beat_buyhold += 1
            total_delta += row["ai_vs_buyhold_pct"]
        print(
            "AI beat the SMA rule on "
            + str(beat_sma)
            + " of "
            + str(len(summary))
            + " stocks"
        )
        print(
            "AI beat buy and hold on "
            + str(beat_buyhold)
            + " of "
            + str(len(summary))
            + " stocks"
        )
        print(
            "average AI vs buy and hold delta: "
            + format(total_delta / len(summary), "+.1f")
            + " percentage points"
        )
        pd.DataFrame(summary).to_csv("results/ai_test/ai_summary.csv", index=False)
        print("saved results/ai_test/ai_summary.csv")
