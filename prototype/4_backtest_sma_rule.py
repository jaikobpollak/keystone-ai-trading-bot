import matplotlib.pyplot as plt
import pandas as pd

stocks = ["AAPL", "MSFT", "TSLA"]
start_money = 10000

plt.figure(figsize=(10, 9))

for s in range(len(stocks)):
    name = stocks[s]
    df = pd.read_csv("data/" + name + "_indicators.csv", index_col=0, parse_dates=True)

    # columns as lists to loop through
    returns = df["Daily_Return"].tolist()
    sma20 = df["SMA20"].tolist()
    sma50 = df["SMA50"].tolist()
    rsi = df["RSI14"].tolist()

    strategy_money = start_money
    buyhold_money = start_money
    strategy_values = []
    buyhold_values = []
    holding = False
    trades = 0

    for i in range(len(df)):
        # hold when SMA20 > SMA50, using yesterday's values
        # (today's aren't known until close)
        if i == 0:
            should_hold = False
        else:
            should_hold = sma20[i - 1] > sma50[i - 1]

        # hold when rsi < 30
        if should_hold == False:
            should_hold = rsi[i - 1] > 70

        if should_hold != holding:
            trades += 1
            holding = should_hold

        # only earns the return on days holding
        if holding:
            strategy_money = strategy_money * (1 + returns[i])

        # buy & hold for comparison
        buyhold_money = buyhold_money * (1 + returns[i])

        strategy_values.append(strategy_money)
        buyhold_values.append(buyhold_money)

    strategy_pct = round((strategy_money - start_money) / start_money * 100, 1)
    buyhold_pct = round((buyhold_money - start_money) / start_money * 100, 1)

    print(name)
    print(
        "  strategy: $"
        + str(round(strategy_money, 2))
        + " ("
        + str(strategy_pct)
        + "%)"
    )
    print(
        "  buy and hold: $"
        + str(round(buyhold_money, 2))
        + " ("
        + str(buyhold_pct)
        + "%)"
    )
    print("  trades:", trades)
    print()

    plt.subplot(3, 1, s + 1)
    plt.plot(df.index, strategy_values, label="Strategy")
    plt.plot(df.index, buyhold_values, label="Buy and hold")
    plt.title(name)
    plt.ylabel("Account value ($)")
    plt.legend()

plt.tight_layout()
plt.savefig("prototype/sma_rule_backtest.png")
plt.show()
