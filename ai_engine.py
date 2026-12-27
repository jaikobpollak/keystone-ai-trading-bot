"""The AI engine: downloads prices, trains the model, and backtests it.

The app (trading_bot_app.py) uses this file. It also runs on its own:
    python ai_engine.py AAPL MSFT
    python ai_engine.py NVDA --auto
"""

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
RETRAIN_EVERY = 21  # trading days between retrains (about a month)
N_TREES = 100  # number of trees that vote in the random forest
# each rule must be based on at least this many days, so it can't memorize a few lucky days
MIN_DAYS_PER_RULE = 100
FEATURES = ["RSI14", "Volatility20", "Volume_Ratio", "Price_Change_20d", "Trend"]

# tree sizes the stopping point search tries (see find_stopping_point)
DEPTHS_TO_TRY = [1, 2, 3, 4, 5, 6]
MIN_DAYS_TO_TRY = [50, 100, 200]
# if training accuracy is more than this many points above test accuracy, the AI is overfitting
OVERFIT_GAP = 5
ALGORITHMS = ["Decision tree", "Random forest"]

# downloads already done this run, so trading_bot_app.py can rerun with new settings without waiting
downloaded = {}
# the date each ticker in downloaded was fetched from Yahoo Finance (like "2026-12-10")
download_dates = {}


def default_settings():
    """The AI settings used when none are given. The app changes these from its settings panel."""
    settings = {}
    settings["algorithm"] = "Decision tree"
    settings["max_depth"] = 3
    settings["min_days"] = MIN_DAYS_PER_RULE  # fewest days each rule can be based on
    # True = find the stopping point instead of using max_depth and min_days
    settings["auto_depth"] = False
    settings["lookahead"] = LOOKAHEAD
    settings["threshold"] = 0.5
    settings["features"] = FEATURES
    return settings


def download_data(ticker):
    """Download 10 years of daily prices for one stock from Yahoo Finance.

    Returns a table (Open, High, Low, Close, Volume), or None if the ticker has no data.
    """
    if ticker in downloaded:
        return downloaded[ticker].copy()
    df = yf.download(ticker, period="10y", interval="1d", auto_adjust=True, progress=False)
    if len(df) == 0:
        return None
    df.columns = df.columns.get_level_values(0)
    downloaded[ticker] = df
    download_dates[ticker] = str(date.today())
    return df.copy()


def add_indicators(df, lookahead=LOOKAHEAD):
    """Add the indicator columns the AI looks at (RSI, volatility, volume, trend).

    Also adds Future_Return, the price change `lookahead` days later that the AI learns to predict.
    """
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

    df = df.dropna().copy()

    # answer the AI learns from; added after dropna so the newest rows
    # (no future price yet) are still kept for the backtest
    df["Future_Return"] = df["Close"].shift(-lookahead) / df["Close"] - 1
    return df


def make_model(settings):
    """Build an untrained model for the algorithm picked in settings."""
    algorithm = settings["algorithm"]
    if algorithm == "Random forest":
        # many small trees that each see a random part of the data, then vote
        return RandomForestClassifier(
            n_estimators=N_TREES,
            max_depth=settings["max_depth"],
            min_samples_leaf=settings.get("min_days", MIN_DAYS_PER_RULE),
            random_state=0,
            n_jobs=-1,
        )
    # small tree so the rules stay readable and it can't memorize noise
    return DecisionTreeClassifier(
        max_depth=settings["max_depth"],
        min_samples_leaf=settings.get("min_days", MIN_DAYS_PER_RULE),
        random_state=0,
    )


def train_model(train, settings=None):
    """Train the model on the training days only.

    x = the indicators on each day, y = did the price go up `lookahead` days later.
    """
    if settings is None:
        settings = default_settings()
    x = train[settings["features"]]
    y = train["Future_Return"] > 0
    model = make_model(settings)
    model.fit(x, y)
    return model


def describe_model(model, settings):
    """Text explaining what the trained model learned.

    Decision tree: its if/else rules. Random forest: how much each indicator mattered.
    """
    features = settings["features"]
    algorithm = settings["algorithm"]
    if algorithm == "Decision tree":
        return export_text(model, feature_names=features, decimals=4)

    text = "How much each indicator mattered to the forest (adds up to 100%):\n\n"
    importances = model.feature_importances_
    for i in range(len(features)):
        text += f"  {features[i]}: {round(importances[i] * 100, 1)}%\n"
    return text


def walk_forward(df, start, end, settings):
    """Step through df from row start to row end one block at a time, like a real bot.

    Before each block the AI retrains on every day before it, so it never sees the future.
    Returns the buy signals, the chance of "up" for each day, how many times it retrained,
    the last model, and the average training accuracy.
    """
    lookahead = settings["lookahead"]
    features = settings["features"]
    threshold = settings["threshold"]
    signals = []
    probs = []
    train_scores = []
    model = None
    for block_start in range(start, end, RETRAIN_EVERY):
        # last few days before the block don't have their future answer yet, so leave them out
        train = df.iloc[: block_start - lookahead]
        model = train_model(train, settings)
        # training accuracy: how often the AI is right on the days it trained on,
        # using the same buy line as the test so the two can be compared
        train_signals = model.predict_proba(train[features])[:, 1] > threshold
        went_up = train["Future_Return"] > 0
        train_scores.append((train_signals == went_up).mean() * 100)

        block = df.iloc[block_start : min(block_start + RETRAIN_EVERY, end)]
        # column 1 = chance the price goes up
        chances = model.predict_proba(block[features])
        for i in range(len(chances)):
            signals.append(chances[i][1] > threshold)
            probs.append(chances[i][1])

    walk = {}
    walk["signals"] = signals
    walk["probs"] = probs
    walk["retrains"] = len(train_scores)
    walk["model"] = model
    walk["train_accuracy"] = round(sum(train_scores) / len(train_scores), 1)
    return walk


def accuracy(signals, future):
    """How often the signals were right, and how often always guessing "up" would have been.

    Right = the price really was higher `lookahead` days later on a buy signal, or wasn't on
    a no-buy signal. Days whose future price isn't known yet (NaN) are skipped.
    """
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
        if signals[i] == went_up:
            correct += 1
    return round(correct / counted * 100, 1), round(ups / counted * 100, 1)


def overfit_note(train_accuracy, test_accuracy):
    """Compare training and test accuracy. Returns the gap and a sentence about it.

    If they are about the same, the AI isn't overfitting. If training accuracy is much
    higher, it memorized its training days.
    """
    gap = round(train_accuracy - test_accuracy, 1)
    if gap > OVERFIT_GAP:
        return gap, (
            f"Overfitting: training accuracy is {gap} pts higher than test accuracy, "
            "so the AI learned noise in its training days"
        )
    return gap, (
        f"Not overfitting: training and test accuracy are within {OVERFIT_GAP} pts of each other"
    )


def find_stopping_point(df, test_start, settings):
    """Find the tree size that does best on new data, before it starts fitting noise.

    Tries every depth in DEPTHS_TO_TRY and min days in MIN_DAYS_TO_TRY on the validation
    period (the 2 years right before the test period), so the test period is never used to
    pick settings. The random forest only tries depths, because 100 trees each time is slow.
    """
    lookahead = settings["lookahead"]
    val_start = test_start - TEST_DAYS
    # the last few validation days' answers are prices from the test period, so don't score them
    val_future = df["Future_Return"].iloc[val_start : test_start - lookahead].tolist()

    min_days_list = MIN_DAYS_TO_TRY
    if settings["algorithm"] == "Random forest":
        min_days_list = [settings.get("min_days", MIN_DAYS_PER_RULE)]

    rows = []
    best = None
    for depth in DEPTHS_TO_TRY:
        for min_days in min_days_list:
            trial = dict(settings)
            trial["max_depth"] = depth
            trial["min_days"] = min_days
            walk = walk_forward(df, val_start, test_start, trial)
            val_accuracy, always_up = accuracy(walk["signals"], val_future)
            row = {}
            row["depth"] = depth
            row["min_days"] = min_days
            row["train_accuracy"] = walk["train_accuracy"]
            row["val_accuracy"] = val_accuracy
            row["always_up"] = always_up
            rows.append(row)
            # higher validation accuracy wins; on a tie the smaller, simpler tree wins
            # (rows go from smallest depth up, so only replace best when strictly better)
            if best is None or val_accuracy > best["val_accuracy"]:
                best = row

    search = {}
    search["rows"] = rows
    search["best"] = best
    search["val_start"] = df.index[val_start].date()
    search["val_end"] = df.index[test_start - 1].date()
    return search


def describe_search(search):
    """Text table of the stopping point search, with the best row marked."""
    text = (
        "Stopping point search on the validation period "
        f"{search['val_start']} to {search['val_end']}\n"
        "(the 2 years before the test, so the test period is never used to pick settings)\n\n"
    )
    text += "depth  min days  train acc  validation acc\n"
    for row in search["rows"]:
        line = (
            str(row["depth"]).rjust(5)
            + str(row["min_days"]).rjust(10)
            + f"{row['train_accuracy']}%".rjust(11)
            + f"{row['val_accuracy']}%".rjust(16)
        )
        if row is search["best"]:
            line += "  <-- picked"
        text += f"{line}\n"
    text += f"\nAlways guessing 'up' on the validation period: {search['rows'][0]['always_up']}%\n"
    return text


def draw_search(ax, ticker, search):
    """Draw training and validation accuracy for each depth, using the picked min days.

    Training accuracy keeps going up as the tree grows, but validation accuracy stops
    improving. That turning point is the stopping point.
    """
    best = search["best"]
    depths = []
    train = []
    val = []
    for row in search["rows"]:
        if row["min_days"] == best["min_days"]:
            depths.append(row["depth"])
            train.append(row["train_accuracy"])
            val.append(row["val_accuracy"])
    ax.plot(depths, train, marker="o", label="Training accuracy (days it learned from)")
    ax.plot(depths, val, marker="o", label="Validation accuracy (new days)")
    ax.axhline(
        search["rows"][0]["always_up"],
        color="gray",
        linestyle="--",
        linewidth=1,
        label="Always guessing up",
    )
    ax.axvline(best["depth"], color="green", linestyle=":", label="Picked depth")
    ax.set_title(
        f"{ticker} stopping point (min {best['min_days']} days per rule), "
        f"validation {search['val_start']} to {search['val_end']}"
    )
    ax.set_xlabel("Max depth (rule levels)")
    ax.set_ylabel("Accuracy (%)")
    ax.legend()


def save_search_plot(ticker, search):
    """Save the stopping point chart to results/stopping_point/ and return its file name."""
    os.makedirs("results/stopping_point", exist_ok=True)
    fig = plt.figure(figsize=(9, 5))
    draw_search(fig.add_subplot(1, 1, 1), ticker, search)
    fig.tight_layout()
    file_name = f"results/stopping_point/{ticker}_stopping_point.png"
    fig.savefig(file_name)
    plt.close(fig)
    return file_name


def run_backtest(returns, signals):
    """Simulate trading START_MONEY with a list of signals (True = own the stock, False = cash).

    Returns the final money, the account value each day, trades, days held, and max drop.
    """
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


def max_drawdown(values):
    """The biggest drop from a previous high, as a percent.

    This is the worst loss you would have sat through using a strategy.
    """
    peak = values[0]
    worst = 0
    for v in values:
        peak = max(peak, v)
        drop = (peak - v) / peak
        worst = max(worst, drop)
    return round(worst * 100, 1)


def percent(money):
    """Turn a final money amount into percent gain or loss from START_MONEY."""
    return round((money - START_MONEY) / START_MONEY * 100, 1)


def print_line(name, results, total_days):
    """Print one line of results for a strategy."""
    print(
        f"  {name}: ${round(results['money'], 2)} ({percent(results['money'])}%), "
        f"max drop {results['drawdown']}%, trades {results['trades']}, "
        f"days in market {results['days_held']}/{total_days}"
    )


def save_plot(ticker, test, ai, sma, buyhold, algorithm):
    """Save the results chart to results/ai_test/ and return its file name.

    Top: account value for the AI, the SMA rule, and buy and hold.
    Bottom: AI money minus buy and hold money on each day.
    """
    delta = []
    for i in range(len(ai["values"])):
        delta.append(ai["values"][i] - buyhold["values"][i])

    plt.figure(figsize=(10, 8))
    plt.subplot(2, 1, 1)
    plt.plot(test.index, ai["values"], label=f"AI ({algorithm})")
    plt.plot(test.index, sma["values"], label="SMA20 > SMA50 rule")
    plt.plot(test.index, buyhold["values"], label="Buy and hold")
    plt.title(
        f"{ticker} test period {test.index[0].date()} to {test.index[-1].date()} "
        f"(AI retrained every {RETRAIN_EVERY} days, never sees the future)"
    )
    plt.ylabel("Account value ($)")
    plt.legend()

    plt.subplot(2, 1, 2)
    plt.plot(test.index, delta, color="purple")
    plt.axhline(0, color="gray", linewidth=1)
    plt.title("AI minus buy and hold (above 0 = AI is ahead)")
    plt.ylabel("Delta ($)")
    plt.tight_layout()
    file_name = f"results/ai_test/{ticker}_ai_test.png"
    plt.savefig(file_name)
    plt.close()
    return file_name


def run_test(ticker, settings=None):
    """Run the whole test for one stock.

    Downloads prices, adds indicators, walks through the test period retraining the AI, and
    backtests all 3 strategies. Returns a dict with everything, or a dict with just "error"
    if the stock can't be tested.
    """
    if settings is None:
        settings = default_settings()
    # copy, so the stopping point search doesn't change the app's settings
    settings = dict(settings)

    ticker = ticker.strip().upper()
    df = download_data(ticker)
    if df is None:
        return {"error": f"no data found for {ticker}, check the ticker"}

    # dates of the full download, saved before add_indicators drops the first ~50 days
    data_start = df.index[0].date()
    data_end = df.index[-1].date()
    data_days = len(df)

    df = add_indicators(df, settings["lookahead"])
    if len(df) < TEST_DAYS + 500:
        return {"error": f"not enough history for {ticker} (needs about 4+ years)"}

    test = df.iloc[-TEST_DAYS:]
    test_start = len(df) - TEST_DAYS

    # stopping point: pick depth (and min days) on the 2 years before the test period
    search = None
    if settings.get("auto_depth"):
        if len(df) < 2 * TEST_DAYS + 500:
            return {
                "error": f"not enough history for {ticker} "
                "to find the stopping point (needs about 6+ years)"
            }
        search = find_stopping_point(df, test_start, settings)
        settings["max_depth"] = search["best"]["depth"]
        settings["min_days"] = search["best"]["min_days"]

    walk = walk_forward(df, test_start, len(df), settings)
    ai_signals = walk["signals"]
    ai_probs = walk["probs"]
    retrains = walk["retrains"]
    model = walk["model"]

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
    test_accuracy, always_up = accuracy(ai_signals, test["Future_Return"].tolist())
    gap, note = overfit_note(walk["train_accuracy"], test_accuracy)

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
    result["accuracy"] = test_accuracy
    result["always_up"] = always_up
    result["train_accuracy"] = walk["train_accuracy"]
    result["overfit_gap"] = gap
    result["overfit_note"] = note
    result["search"] = search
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


def summary_row(result):
    """One row of ai_summary.csv for a finished test."""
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
    row["train_accuracy"] = result["train_accuracy"]
    row["overfit_gap"] = result["overfit_gap"]
    row["always_up_accuracy"] = result["always_up"]
    row["max_depth"] = result["settings"]["max_depth"]
    row["min_days"] = result["settings"]["min_days"]
    return row


def run_and_save(ticker, settings=None):
    """Test one stock, then print and save the results.

    Returns a row for ai_summary.csv, or None if the stock can't be tested.
    """
    ticker = ticker.strip().upper()
    print(f"Downloading {ticker}...")
    result = run_test(ticker, settings)
    if "error" in result:
        print(f"  {result['error']}")
        print()
        return None

    df = result["df"]
    test = result["test"]
    ai = result["ai"]
    sma = result["sma"]
    buyhold = result["buyhold"]
    delta_money = result["delta_money"]

    print(
        f"{ticker} tested {test.index[0].date()} to {test.index[-1].date()}, "
        f"AI retrained {result['retrains']} times (data from {df.index[0].date()})"
    )
    print(
        f"  data: Yahoo Finance daily prices, {result['data_start']} to {result['data_end']} "
        f"({result['data_days']} trading days), downloaded on {result['downloaded_on']}"
    )
    print_line("AI", ai, len(test))
    print_line("SMA rule", sma, len(test))
    print_line("buy and hold", buyhold, len(test))
    sign = "+"
    if delta_money < 0:
        sign = "-"
    print(
        f"  AI vs buy and hold: {sign}${abs(delta_money):.2f} "
        f"({result['delta_pct']:+.1f} percentage points)"
    )
    print(f"  AI accuracy: {result['accuracy']}% (always guessing 'up' = {result['always_up']}%)")
    print(
        f"  training accuracy {result['train_accuracy']}% "
        f"vs test accuracy {result['accuracy']}%: {result['overfit_note']}"
    )
    print(
        f"  tree size used: max depth {result['settings']['max_depth']}, "
        f"min {result['settings']['min_days']} days per rule"
    )
    if result["search"] is not None:
        print()
        for line in describe_search(result["search"]).splitlines():
            print(f"    {line}")
        print(f"  saved {save_search_plot(ticker, result['search'])}")

    rules = describe_model(result["model"], result["settings"])
    rules_file = f"results/ai_rules/{ticker}_ai_rules.txt"
    with open(rules_file, "w") as f:
        f.write(rules)
    plot_file = save_plot(ticker, test, ai, sma, buyhold, result["settings"]["algorithm"])
    print(f"  saved {plot_file} and {rules_file}")
    print()

    return summary_row(result)


if __name__ == "__main__":
    os.makedirs("results/ai_test", exist_ok=True)
    os.makedirs("results/ai_rules", exist_ok=True)

    # tickers from the command line, otherwise the 3 prototype stocks
    # add --auto to find the stopping point (best depth) instead of using depth 3
    settings = default_settings()
    tickers = []
    for arg in sys.argv[1:]:
        if arg == "--auto":
            settings["auto_depth"] = True
        else:
            tickers.append(arg)
    if len(tickers) == 0:
        tickers = ["AAPL", "MSFT", "TSLA"]

    summary = []
    for t in tickers:
        row = run_and_save(t, settings)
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
        print(f"AI beat the SMA rule on {beat_sma} of {len(summary)} stocks")
        print(f"AI beat buy and hold on {beat_buyhold} of {len(summary)} stocks")
        print(
            f"average AI vs buy and hold delta: {total_delta / len(summary):+.1f} percentage points"
        )
        pd.DataFrame(summary).to_csv("results/ai_test/ai_summary.csv", index=False)
        print("saved results/ai_test/ai_summary.csv")
