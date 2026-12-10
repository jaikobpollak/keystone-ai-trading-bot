import os

import pandas as pd

# Part 4: simple results interface.
# Reads results/ai_test/ai_summary.csv and the saved charts, then builds results/report.html
# Run ai_test.py first, then: python make_report.py

SUMMARY_FILE = "results/ai_test/ai_summary.csv"
REPORT_FILE = "results/report.html"


# turns a number into text like "+12.3%" or "-4.5%"
def signed(value, end):
    if value >= 0:
        return "+" + str(value) + end
    return str(value) + end


# green if the number is good for the AI, red if bad
def color_class(value):
    if value >= 0:
        return "good"
    return "bad"


# builds one row of the results table for a stock
def table_row(row):
    html = "<tr>"
    html += "<td><b>" + row["ticker"] + "</b></td>"
    html += "<td>" + signed(row["ai_pct"], "%") + "</td>"
    html += "<td>" + signed(row["sma_pct"], "%") + "</td>"
    html += "<td>" + signed(row["buyhold_pct"], "%") + "</td>"
    html += (
        "<td class='"
        + color_class(row["ai_vs_buyhold_pct"])
        + "'>"
        + signed(row["ai_vs_buyhold_pct"], " pts")
        + "</td>"
    )
    html += (
        "<td>"
        + str(row["ai_drawdown"])
        + "% / "
        + str(row["buyhold_drawdown"])
        + "%</td>"
    )
    html += (
        "<td>"
        + str(row["ai_accuracy"])
        + "% / "
        + str(row["always_up_accuracy"])
        + "%</td>"
    )
    html += "<td>" + str(row["ai_trades"]) + "</td>"
    html += "</tr>\n"
    return html


# builds the section for one stock: its chart and the rules the AI learned
def stock_section(ticker):
    html = "<div class='card'>\n<h3>" + ticker + "</h3>\n"
    if os.path.exists("results/ai_test/" + ticker + "_ai_test.png"):
        html += "<img src='ai_test/" + ticker + "_ai_test.png'>\n"
    rules_file = "results/ai_rules/" + ticker + "_ai_rules.txt"
    if os.path.exists(rules_file):
        f = open(rules_file)
        rules = f.read()
        f.close()
        html += (
            "<details><summary>Rules the AI learned (latest retrain)</summary><pre>"
            + rules
            + "</pre></details>\n"
        )
    html += "</div>\n"
    return html


if not os.path.exists(SUMMARY_FILE):
    print("no results found, run ai_test.py first")
else:
    summary = pd.read_csv(SUMMARY_FILE)
    rows = summary.to_dict("records")

    beat_buyhold = 0
    beat_sma = 0
    total_delta = 0
    for row in rows:
        if row["ai_pct"] > row["buyhold_pct"]:
            beat_buyhold += 1
        if row["ai_pct"] > row["sma_pct"]:
            beat_sma += 1
        total_delta += row["ai_vs_buyhold_pct"]
    avg_delta = round(total_delta / len(rows), 1)

    html = """<!doctype html>
<html><head><meta charset="utf-8"><title>AI Trading Results</title>
<style>
body { font-family: Arial, sans-serif; background: #f4f5f7; color: #222; margin: 0; padding: 20px; }
.page { max-width: 1000px; margin: auto; }
h1 { margin-bottom: 4px; }
.sub { color: #666; margin-top: 0; }
.stats { display: flex; gap: 12px; flex-wrap: wrap; margin: 20px 0; }
.stat { background: white; border-radius: 8px; padding: 14px 18px; flex: 1; min-width: 150px; }
.stat .num { font-size: 28px; font-weight: bold; }
.stat .label { color: #666; font-size: 14px; }
table { width: 100%; border-collapse: collapse; background: white; border-radius: 8px; overflow: hidden; }
th, td { padding: 10px; text-align: right; border-bottom: 1px solid #eee; }
th:first-child, td:first-child { text-align: left; }
th { background: #2d3e50; color: white; font-size: 14px; }
.good { color: #1a7f37; font-weight: bold; }
.bad { color: #c62828; font-weight: bold; }
.card { background: white; border-radius: 8px; padding: 16px; margin: 20px 0; }
.card img { width: 100%; }
pre { background: #f4f5f7; padding: 10px; overflow-x: auto; font-size: 12px; }
.note { color: #666; font-size: 14px; }
</style></head><body><div class="page">
<h1>AI Trading Bot: Results</h1>
<p class="sub">Decision tree or random forest AI, retrained every 21 trading days, tested on 2 years of data it never trained on. Started with $10,000.</p>
"""

    html += "<div class='stats'>\n"
    html += (
        "<div class='stat'><div class='num'>"
        + str(len(rows))
        + "</div><div class='label'>stocks tested</div></div>\n"
    )
    html += (
        "<div class='stat'><div class='num'>"
        + str(beat_buyhold)
        + " / "
        + str(len(rows))
        + "</div><div class='label'>AI beat buy and hold</div></div>\n"
    )
    html += (
        "<div class='stat'><div class='num'>"
        + str(beat_sma)
        + " / "
        + str(len(rows))
        + "</div><div class='label'>AI beat the SMA rule</div></div>\n"
    )
    html += (
        "<div class='stat'><div class='num "
        + color_class(avg_delta)
        + "'>"
        + signed(avg_delta, " pts")
        + "</div><div class='label'>average AI vs buy and hold</div></div>\n"
    )
    html += "</div>\n"

    html += "<table>\n<tr><th>Stock</th><th>AI</th><th>SMA rule</th><th>Buy and hold</th><th>AI vs buy and hold</th><th>Max drop (AI / B&amp;H)</th><th>Accuracy (AI / always up)</th><th>AI trades</th></tr>\n"
    for row in rows:
        html += table_row(row)
    html += "</table>\n"
    html += "<p class='note'>pts = percentage points. If the AI's accuracy is close to \"always up\", it didn't find a strong pattern. No trading fees included.</p>\n"

    html += "<h2>Charts</h2>\n"
    for row in rows:
        html += stock_section(row["ticker"])

    html += "</div></body></html>\n"

    f = open(REPORT_FILE, "w", encoding="utf-8")
    f.write(html)
    f.close()
    print("saved " + REPORT_FILE + ", open it in your browser")
