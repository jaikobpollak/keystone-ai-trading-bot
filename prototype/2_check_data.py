from pathlib import Path
import pandas as pd  
tickers = ["AAPL", "MSFT", "TSLA"]

for ticker in tickers:

    file_name = "data/" + ticker + ".csv"
    df = pd.read_csv(file_name)

    print("=====", ticker, "=====")
    print(df.tail(3))
    print("Missing values per column:")
    print(df.isnull().sum())
    print("Columns:", df.columns)
    print()