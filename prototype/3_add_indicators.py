import pandas as pd

stocks = ["AAPL", "MSFT", "TSLA"]

for name in stocks:
    df = pd.read_csv("data/" + name + ".csv", index_col=0, parse_dates=True)

    # 20 & 50 day simple moving average
    df["SMA20"] = df["Close"].rolling(20).mean()
    df["SMA50"] = df["Close"].rolling(50).mean()

    # daily return (decimal, 0.01 = 1%)
    df["Daily_Return"] = df["Close"].pct_change()

    # 20 day volatility
    df["Volatility20"] = df["Daily_Return"].rolling(20).std()

    # 20 day avg volume & today's volume / avg
    df["Volume_Avg20"] = df["Volume"].rolling(20).mean()
    df["Volume_Ratio"] = df["Volume"] / df["Volume_Avg20"]

    # 20 day price change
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
    df = df.dropna()

    df.to_csv("data/" + name + "_indicators.csv")

    print(name, "- rows:", len(df))
    print(df.tail(3))
    print()
