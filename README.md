# Keystone AI Trading Bot

A desktop app for testing a simple AI trading strategy on past stock prices. It trains a decision tree on about 10 years of daily data, simulates trading $10,000 over the last 2 years, and compares the result with buy and hold.

It's made for beginners who want to see how this works and where it goes wrong. It only runs simulations: it never connects to a broker, and you don't need an account or API key. It isn't financial advice.

![The app after testing AAPL, MSFT and TSLA. The AAPL chart shows the AI behind buy and hold](docs/app.png)

## Results so far

The AI doesn't reliably beat buy and hold. This is the default decision tree, tested on Dec 10, 2024 to Dec 14, 2026:

| Stock | AI | SMA rule | Buy and hold | AI accuracy | Always guessing "up" |
|---|---|---|---|---|---|
| AAPL | -8.6% | +9.1% | +35.3% | 50.7% | 54.9% |
| MSFT | +2.5% | -8.3% | -1.9% | 50.5% | 52.3% |
| TSLA | +41.2% | -6.2% | -9.6% | 50.1% | 47.9% |

It made more than buy and hold on two of the three, but its predictions were right about half the time, so that could easily be luck. When I ran the same test again 10 days later (ending Dec 24), it only beat buy and hold on TSLA:

| Stock | AI | Buy and hold | Ahead or behind on Dec 14 | On Dec 24 |
|---|---|---|---|---|
| AAPL | +1.4% | +36.9% | -43.9 points | -35.5 points |
| MSFT | +3.3% | +8.6% | +4.4 points | -5.3 points |
| TSLA | +19.2% | -6.5% | +50.8 points | +25.7 points |

A strategy that really worked shouldn't change that much in 10 days.

The AI was also right 58-61% of the time on the days it trained on, but only about 50% on new days. That means it's overfitting:

![Training accuracy is 58 to 61 percent and test accuracy is about 50 percent](results/ai_test/train_vs_test_accuracy.png)

## Setup

You need [Python](https://www.python.org/downloads/) 3.12 or newer. Download this repo (**Code > Download ZIP**, then unzip it) and open a terminal in the folder. On Windows, you can type `cmd` in File Explorer's address bar.

Windows (Command Prompt):
```
py -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Mac or Linux:
```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

On Windows, double-click `run_app.bat`. On any system, with the environment activated:
```
python trading_bot_app.py
```
Type some tickers, press **Run**, and click a row to see that stock's charts, stats, and the rules the AI learned. **Auto-pick tree size** lets the app choose how big the tree should be.

It also works without the window:
```
python ai_engine.py AAPL MSFT
python ai_engine.py NVDA --auto
```

## How it works

- **Data:** daily prices from Yahoo Finance, through `yfinance`.
- **Inputs:** RSI, 20-day volatility, volume compared with its average, 20-day price change, and the gap between the 20-day and 50-day average price.
- **Prediction:** will the price be higher 5 trading days from now? You can use a decision tree or a random forest.
- **Trading rule:** own the stock when the chance of "up" is above the buy line (50% by default), otherwise hold cash.
- **Walk-forward test:** the model retrains every 21 trading days and only uses days whose answer was already known at that point.
- **Overfitting check:** training accuracy is shown next to test accuracy, with a warning if the gap is over 5 points.
- **Tree size:** auto-pick tries 18 sizes on the 2 years before the test period, so the test period is never used to choose one.
- **SMA rule:** a simple comparison strategy that owns the stock when its 20-day average price is above its 50-day average.

## Known limits

- No trading fees, slippage or taxes.
- It assumes you can buy at the same closing price the signal was calculated from.
- One 2-year test per stock is a small sample.
- If you change settings after seeing a test result, the next result on that same period isn't a fair test.

Next, I'm adding a plain-English reason for every trade, tests on more time periods, and trading fees.

## Tests

```
pip install pytest
python -m pytest
```
The tests use made-up prices, so they don't need internet. Some of them change prices in the "future" and check that the AI's earlier decisions stay the same.

## Files

- `trading_bot_app.py`: the app window
- `ai_engine.py`: data, model and backtest
- `tests/`: automated tests
- `results/`: saved charts, numbers and learned rules from the run above
- `docs/`: the app screenshot above
- `prototype/`: my first version from October 2026. Run its four scripts in order from the main folder.

## Troubleshooting

- **"Python was not found"** (Windows): make sure you typed `py`, not `python`, in the first setup command. If `py` isn't found either, install Python from the link above and open a new terminal.
- **"no data found":** check the ticker and your internet. Yahoo also blocks downloads for a while if you make a lot of them.
- **`run_app.bat` can't find the path:** do the setup steps first.
- **`No module named tkinter`** (Mac or Linux): `brew install python-tk` or `sudo apt install python3-tk`.

## About

I'm Jaikob, and this is my Keystone, a year-long high school project. It was built with help from Claude Code, an AI coding tool, which wrote most of the code. I decide what it should do, how it gets tested, and what to fix next.

If you find a mistake or something confusing, please open an issue. I'd especially like to know about any problems with the backtest.

[MIT License](LICENSE)
