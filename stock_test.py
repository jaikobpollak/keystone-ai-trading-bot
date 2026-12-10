import os
import sys
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

START_MONEY = 10000


def download_data(ticker):
    df = yf.download(ticker, period="2y", interval="1d",
                     auto_adjust=True, progress=False)
    if len(df) == 0:
        return None
    df.columns = df.columns.get_level_values(0)
    return df


def add_indicators(df):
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

    # drop rows without a full 50 day average
    return df.dropna()


def should_hold(sma20, sma50, rsi):
    # strategy rule, change this to test a different strategy
    if sma20 > sma50:
        return True
    if rsi > 70:
        return True
    return False


def run_backtest(df):
    returns = df["Daily_Return"].tolist()
    sma20 = df["SMA20"].tolist()
    sma50 = df["SMA50"].tolist()
    rsi = df["RSI14"].tolist()

    strategy_money = START_MONEY
    buyhold_money = START_MONEY
    strategy_values = []
    buyhold_values = []
    holding = False
    trades = 0
    days_held = 0

    for i in range(len(df)):
        # decide with yesterday's values (today's aren't known until close)
        if i == 0:
            hold_today = False
        else:
            hold_today = should_hold(sma20[i - 1], sma50[i - 1], rsi[i - 1])

        if hold_today != holding:
            trades += 1
            holding = hold_today

        if holding:
            strategy_money = strategy_money * (1 + returns[i])
            days_held += 1

        buyhold_money = buyhold_money * (1 + returns[i])

        strategy_values.append(strategy_money)
        buyhold_values.append(buyhold_money)

    results = {}
    results["strategy_money"] = strategy_money
    results["buyhold_money"] = buyhold_money
    results["strategy_values"] = strategy_values
    results["buyhold_values"] = buyhold_values
    results["trades"] = trades
    results["days_held"] = days_held
    return results


def percent(money):
    return round((money - START_MONEY) / START_MONEY * 100, 1)


def print_results(ticker, df, results):
    print(ticker + " (" + str(df.index[0].date()) + " to " + str(df.index[-1].date()) + ")")
    print("  strategy: $" + str(round(results["strategy_money"], 2)) + " (" + str(percent(results["strategy_money"])) + "%)")
    print("  buy and hold: $" + str(round(results["buyhold_money"], 2)) + " (" + str(percent(results["buyhold_money"])) + "%)")
    print("  trades:", results["trades"])
    print("  days in the market: " + str(results["days_held"]) + " of " + str(len(df)))
    if results["strategy_money"] > results["buyhold_money"]:
        print("  winner: strategy")
    else:
        print("  winner: buy and hold")
    print()


def save_plot(ticker, df, results):
    plt.figure(figsize=(10, 5))
    plt.plot(df.index, results["strategy_values"], label="Strategy")
    plt.plot(df.index, results["buyhold_values"], label="Buy and hold")
    plt.title(ticker + " backtest")
    plt.ylabel("Account value ($)")
    plt.legend()
    plt.tight_layout()
    file_name = "results/backtest/" + ticker + "_backtest.png"
    plt.savefig(file_name)
    plt.close()
    print("  saved " + file_name)
    print()


def test_stock(ticker):
    ticker = ticker.strip().upper()
    print("Downloading " + ticker + "...")
    df = download_data(ticker)
    if df is None:
        print("  no data found for " + ticker + ", check the ticker")
        print()
        return

    df = add_indicators(df)
    if len(df) == 0:
        print("  not enough data for " + ticker + " (needs 50+ days)")
        print()
        return

    df.to_csv("data/" + ticker + "_indicators.csv")
    results = run_backtest(df)
    print_results(ticker, df, results)
    save_plot(ticker, df, results)


os.makedirs("data", exist_ok=True)
os.makedirs("results/backtest", exist_ok=True)

# tickers from the command line, otherwise ask
if len(sys.argv) > 1:
    tickers = sys.argv[1:]
else:
    tickers = input("Enter ticker(s) separated by spaces: ").split()

for t in tickers:
    test_stock(t)
