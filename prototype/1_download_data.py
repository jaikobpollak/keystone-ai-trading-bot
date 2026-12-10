import yfinance as yf

TICKERS = ["AAPL", "MSFT", "TSLA"]

for ticker in TICKERS:
    df = yf.download(ticker, period="2y", interval="1d",
                     auto_adjust=True, progress=False)

    df.columns = df.columns.get_level_values(0)

    df.to_csv(f"data/{ticker}.csv")
    print(f"{ticker}: {len(df)} rows, {df.index[0].date()} to {df.index[-1].date()}")