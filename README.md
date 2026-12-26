# Keystone AI Trading Bot

A free, open source desktop app that lets beginners test an AI stock trading strategy on real past prices, without risking any money.

You type a stock ticker and press Run. The app downloads about 10 years of daily prices, trains a small AI model on them, and shows what would have happened if the AI had traded $10,000 of pretend money over the last 2 years. It compares the AI with two simple strategies and shows you the rules the AI learned.

**This is a learning project, not financial advice.** It never connects to a broker or places real trades. No account or API key is needed.

## Does the AI beat the market?

Not reliably, and the app is built to show you that honestly. This is a run from December 2026 with the default settings (test period: Dec 10, 2024 to Dec 14, 2026):

| Stock | AI | SMA rule | Buy and hold | AI accuracy | Always guessing "up" |
|---|---|---|---|---|---|
| AAPL | -8.6% | +9.1% | +35.3% | 50.7% | 54.9% |
| MSFT | +2.5% | -8.3% | -1.9% | 50.5% | 52.3% |
| TSLA | +41.2% | -6.2% | -9.6% | 50.1% | 47.9% |

The AI made more money than buy and hold on 2 of the 3 stocks, but its predictions were right only about half the time, which is close to a coin flip. That means the wins could easily be luck. It also did much better on the days it trained on than on new days, which is called overfitting:

![Training accuracy is about 58 to 61 percent, test accuracy is about 50 percent](results/ai_test/train_vs_test_accuracy.png)

## Setup

You need [Python](https://www.python.org/downloads/) 3.12 or newer and an internet connection.

1. Download the code: click the green **Code** button on this page, then **Download ZIP**, and unzip it. (Or use `git clone`.)
2. Open a terminal **in the unzipped folder**, the one with `trading_bot_app.py` in it. On Windows, open the folder in File Explorer, click the address bar, type `cmd`, and press Enter.
3. Run these commands one at a time. The last one downloads the libraries and can take a few minutes.

**Windows (Command Prompt):**
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

**Mac or Linux:**
```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

You only do this once. The first command makes a folder called `venv` that keeps this project's libraries separate from the rest of your computer. To uninstall everything, delete the project folder.

## Run the app

**Windows:** double-click `run_app.bat`.

**Any computer:** in the same terminal, run:
```
python trading_bot_app.py
```
If you opened a new terminal, run the `activate` command from Setup first.

Then:
1. Type one or more tickers, like `AAPL MSFT TSLA`, and press **Run**. The first download of each stock takes a few seconds.
2. Click a row in the results table to see that stock.
3. Look through the tabs:
   - **Account value:** the AI's money over time next to the other two strategies.
   - **Price & AI signals:** when the AI owned the stock, and how sure it was.
   - **Stats:** returns, biggest drop, accuracy, and whether the AI is overfitting.
   - **What the AI learned:** the if/else rules from the decision tree.
   - **Stopping point:** how the app picked the tree size (see below).
4. Turn on **Auto-pick tree size** and run again to let the app choose how big the decision tree should be.
5. Press **Save results** to save the charts and numbers to the `results/` folder.

### Run it without the window

```
python ai_engine.py AAPL
python ai_engine.py AAPL NVDA KO
python ai_engine.py NVDA --auto
```
This prints the results and saves the charts to `results/`. `--auto` is the same as **Auto-pick tree size**. With no tickers, it tests AAPL, MSFT and TSLA.

## How it works

1. **Get the data.** Daily prices come from Yahoo Finance through the `yfinance` library.
2. **Calculate clues.** The AI looks at 5 indicators: momentum (RSI), how jumpy the price is (volatility), trading volume compared with normal, the 20-day price change, and the trend (20-day average price compared with the 50-day average).
3. **Train the AI.** A decision tree (or a random forest, which is many trees voting) learns to answer one question: will the price be higher 5 trading days from now?
4. **Make pretend trades.** If the chance of "up" is above 50%, the bot holds the stock. If not, it holds cash.
5. **Test it fairly.** The test covers the last 2 years. Before each prediction, the AI has only seen earlier days, and it retrains about once a month, like a real bot would.
6. **Compare.** The result is shown next to buy and hold, and next to a simple rule that holds the stock when its 20-day average price is above its 50-day average (the SMA rule).

**Checking for overfitting.** A model overfits when it memorizes its training days instead of learning patterns that work on new days. The app shows training accuracy next to test accuracy, and warns you if training is more than 5 points higher.

**Finding the stopping point.** With **Auto-pick tree size** on, the app tries different tree sizes on the 2 years *before* the test period and keeps the one that did best. The test period is never used to pick it.

## Known limits

- No trading fees or price slippage, so real results would be worse.
- It tests one 2-year period at a time, so one good result doesn't prove much.
- If you change the buy line or other settings after seeing a test result, the new result is tuned to that test and isn't a fair one.
- Accuracy is close to a coin flip so far.

**Next up:** a plain-English reason for every trade, tests on more time periods, and trading fees.

## If something goes wrong

- **`python` is not recognized:** reinstall Python and check "Add python.exe to PATH", then open a new terminal.
- **"The system cannot find the path specified" from `run_app.bat`:** do the Setup steps first.
- **"no data found":** check the ticker and your internet connection. Yahoo sometimes blocks downloads for a while if you make a lot of them, so waiting a bit can fix it.
- **"not enough history":** the stock needs at least 4 years of prices, or 6 with auto-pick.
- **`No module named tkinter` (Mac or Linux):** install it with `brew install python-tk` or `sudo apt install python3-tk`.

## Files

| File | What it does |
|---|---|
| `trading_bot_app.py` | The app window. |
| `ai_engine.py` | Downloads data, trains the AI, and runs the tests. |
| `run_app.bat` | Double-click to open the app on Windows (after Setup). |
| `requirements.txt` | The Python libraries the project needs. |
| `results/ai_test/` | Saved charts, and `ai_summary.csv` with the numbers. |
| `results/ai_rules/` | The rules the AI learned for each stock. |
| `prototype/` | The first version, from October 2026. |

The saved results for AAPL, MSFT and TSLA are from December 2026. The ones for AMD, JPM, KO, MSTR, NVDA and SPY are from an earlier version in October 2026, so don't compare them directly.

To run the prototype, use these in order from the main folder. Each step uses the files from the step before it:
```
python prototype/1_download_data.py
python prototype/2_check_data.py
python prototype/3_add_indicators.py
python prototype/4_backtest_sma_rule.py
```

## About this project

I'm Jaikob, and this is my Keystone, a year-long high school project. The app and the AI engine were built with Claude Code, an AI coding tool, as a proof of concept. My part is deciding what to build, how to test it honestly, and what to improve next.

**Feedback is welcome.** If something is confusing, broken or wrong, please open an issue in the **Issues** tab.
