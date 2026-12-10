# Keystone AI Trading Bot

A beginner-friendly AI stock backtester built for my Keystone project. It downloads 10 years of daily prices for any stock, calculates indicators (RSI, volatility, volume, trend), and trains a decision tree or random forest to predict whether the price will be higher a few days later. It then tests the AI on the last 2 years of data it never trained on, retraining every 21 trading days like a real bot would, and compares the result against a simple SMA rule and plain buy and hold.

## Files

| File | What it does |
|---|---|
| `trading_bot_app.py` | **Main program.** Window where you type tickers, pick the AI settings, press Run, and see charts, stats and the AI's rules. Save results writes everything to `results/`. |
| `ai_engine.py` | The AI engine the app uses: downloads data, adds indicators, trains the model, runs the walk-forward backtest. Can also run on its own from the command line. |
| `requirements.txt` | Python libraries the project needs. |
| `prototype/1_download_data.py` | October prototype, step 1: downloads 2 years of prices for AAPL, MSFT, TSLA into `data/`. |
| `prototype/2_check_data.py` | Step 2: prints the last rows and missing values of each downloaded file. |
| `prototype/3_add_indicators.py` | Step 3: adds SMA, RSI, volatility and volume indicators and saves `data/<TICKER>_indicators.csv`. |
| `prototype/4_backtest_sma_rule.py` | Step 4: backtests the SMA20 > SMA50 rule vs buy and hold and saves the chart. |
| `prototype/sma_rule_backtest.png` | Chart made by step 4. |
| `data/` | Downloaded price data (made by the prototype, not saved in git). |
| `results/ai_test/` | One chart per stock (AI vs SMA rule vs buy and hold) and `ai_summary.csv` with every stock's results. |
| `results/ai_rules/` | What the AI learned for each stock (decision tree rules or random forest indicator importance). |

## Setup (Windows CMD, once)

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

After that, run `venv\Scripts\activate` each time you open a new CMD window.

## How to run

Run everything from the main project folder.

**The app (main program):**
```
python trading_bot_app.py
```

**The AI engine on its own** (prints results and saves charts, rules and `ai_summary.csv`; with no tickers it tests AAPL, MSFT and TSLA):
```
python ai_engine.py AAPL
python ai_engine.py AAPL NVDA KO
```

**The October prototype** (run in order, each step uses the files the step before it saved):
```
python prototype/1_download_data.py
python prototype/2_check_data.py
python prototype/3_add_indicators.py
python prototype/4_backtest_sma_rule.py
```
