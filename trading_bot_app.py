import os
import threading
import tkinter as tk
from tkinter import ttk

import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

import ai_engine

# Part 4: results interface. Type tickers, pick the AI and its settings, press Run.
# Run with: python trading_bot_app.py

# one-line description shown under the algorithm menu
ALGORITHM_INFO = {
    "Decision tree": "Learns a few if/else rules from the indicators. Easy to read.",
    "Random forest": "Many decision trees, each trained on random parts of the data, vote together.",
}

runs = []  # every finished test this session, newest last
messages = []  # filled by the background thread, read by check_worker()
busy = False

# ---------- settings panel ----------


# reads one whole number from a settings box, adds a message to errors if it's bad
def read_int(var, name, low, high, errors):
    try:
        value = int(var.get())
    except (tk.TclError, ValueError):
        errors.append(name + " must be a whole number")
        return low
    if value < low or value > high:
        errors.append(name + " must be between " + str(low) + " and " + str(high))
    return value


# turns the settings panel into a settings dict for ai_engine.run_test
# returns (settings, list of error messages)
def read_settings():
    errors = []
    settings = ai_engine.default_settings()
    settings["algorithm"] = algorithm_var.get()
    settings["max_depth"] = read_int(depth_var, "Max depth", 1, 20, errors)
    settings["lookahead"] = read_int(lookahead_var, "Predict days ahead", 1, 60, errors)
    settings["threshold"] = (
        read_int(threshold_var, "Buy if chance above", 1, 99, errors) / 100
    )

    features = []
    for name in ai_engine.FEATURES:
        if feature_vars[name].get():
            features.append(name)
    if len(features) == 0:
        errors.append("pick at least one indicator")
    settings["features"] = features
    settings["auto_depth"] = auto_depth_var.get()
    return settings, errors


def reset_settings():
    defaults = ai_engine.default_settings()
    algorithm_var.set(defaults["algorithm"])
    depth_var.set(defaults["max_depth"])
    lookahead_var.set(defaults["lookahead"])
    threshold_var.set(int(defaults["threshold"] * 100))
    for name in ai_engine.FEATURES:
        feature_vars[name].set(True)
    auto_depth_var.set(defaults["auto_depth"])
    algorithm_changed(None)


# shows the description of the algorithm picked in the menu
def algorithm_changed(event):
    algorithm_info.config(text=ALGORITHM_INFO[algorithm_var.get()])


# short name for a run's AI settings, shown in the results table
def setup_label(settings):
    if settings["algorithm"] == "Decision tree":
        text = "Tree, depth " + str(settings["max_depth"])
    else:
        text = "Forest, depth " + str(settings["max_depth"])
    if settings.get("auto_depth"):
        text = text.replace("depth", "auto depth")

    # only mention the other settings when they're not the defaults
    defaults = ai_engine.default_settings()
    if settings["min_days"] != defaults["min_days"]:
        text += ", min " + str(settings["min_days"]) + "d"
    if settings["lookahead"] != defaults["lookahead"]:
        text += ", " + str(settings["lookahead"]) + "d ahead"
    if settings["threshold"] != defaults["threshold"]:
        text += ", buy >" + str(int(settings["threshold"] * 100)) + "%"
    if len(settings["features"]) < len(ai_engine.FEATURES):
        text += ", " + str(len(settings["features"])) + " indicators"
    return text


# ---------- running tests ----------


# runs in the background so the window doesn't freeze while downloading/training.
# it never touches widgets (tkinter only allows that on the main thread), it only adds messages
def search_note(settings):
    if not settings["auto_depth"]:
        return ""
    if settings["algorithm"] == "Random forest":
        return ", finding the stopping point (forest search takes about 30 seconds)"
    return ", finding the stopping point"


def worker(tickers, settings):
    for i in range(len(tickers)):
        messages.append(
            [
                "status",
                "Testing "
                + tickers[i]
                + "... ("
                + str(i + 1)
                + " of "
                + str(len(tickers))
                + ")"
                + search_note(settings),
            ]
        )
        try:
            result = ai_engine.run_test(tickers[i], settings)
        except Exception as e:
            result = {"error": tickers[i] + ": " + str(e)}
        messages.append(["result", result])
    messages.append(["done", ""])


def start_run(event=None):
    global busy
    if busy:
        return
    tickers = ticker_entry.get().upper().replace(",", " ").split()
    if len(tickers) == 0:
        status_label.config(text="Type at least one ticker, like AAPL or NVDA MSFT")
        return
    settings, errors = read_settings()
    if len(errors) > 0:
        status_label.config(text="Settings problem: " + "; ".join(errors))
        return

    busy = True
    batch_errors.clear()
    run_button.config(state="disabled")
    status_label.config(text="Starting...")
    thread = threading.Thread(target=worker, args=(tickers, settings), daemon=True)
    thread.start()
    root.after(200, check_worker)


# checks the background thread's messages every 200 ms and updates the window
def check_worker():
    global busy
    last_added = None
    while len(messages) > 0:
        message = messages.pop(0)
        kind = message[0]
        value = message[1]
        if kind == "status":
            status_label.config(text=value)
        elif kind == "result":
            if "error" in value:
                batch_errors.append(value["error"])
            else:
                runs.append(value)
                last_added = len(runs) - 1
                add_table_row(last_added)
        elif kind == "done":
            busy = False

    if last_added is not None:
        table.selection_set(str(last_added))
        table.see(str(last_added))
        update_overall()

    if busy:
        root.after(200, check_worker)
    else:
        run_button.config(state="normal")
        if len(batch_errors) > 0:
            status_label.config(text="Done, but: " + "; ".join(batch_errors))
        else:
            # test period of the newest run (every stock downloaded together has the same dates)
            status_label.config(
                text="Done. Tested on "
                + str(runs[-1]["test_start"])
                + " to "
                + str(runs[-1]["test_end"])
                + ". Click a row to see its results."
            )


def signed(value, end):
    if value >= 0:
        return "+" + str(value) + end
    return str(value) + end


def add_table_row(index):
    result = runs[index]
    # short test period like "Dec 2024 - Dec 2026"
    period = (
        result["test_start"].strftime("%b %Y")
        + " - "
        + result["test_end"].strftime("%b %Y")
    )
    values = [
        result["ticker"],
        period,
        setup_label(result["settings"]),
        signed(ai_engine.percent(result["ai"]["money"]), "%"),
        signed(ai_engine.percent(result["sma"]["money"]), "%"),
        signed(ai_engine.percent(result["buyhold"]["money"]), "%"),
        signed(result["delta_pct"], " pts"),
        str(result["train_accuracy"]) + "% / " + str(result["accuracy"]) + "%",
        str(result["always_up"]) + "%",
    ]
    tag = "behind"
    if result["delta_pct"] >= 0:
        tag = "ahead"
    table.insert("", "end", iid=str(index), values=values, tags=[tag])


def update_overall():
    beat_buyhold = 0
    beat_sma = 0
    total_delta = 0
    for result in runs:
        if result["ai"]["money"] > result["buyhold"]["money"]:
            beat_buyhold += 1
        if result["ai"]["money"] > result["sma"]["money"]:
            beat_sma += 1
        total_delta += result["delta_pct"]
    n = str(len(runs))
    overall_label.config(
        text="All "
        + n
        + " runs: AI beat buy and hold "
        + str(beat_buyhold)
        + " of "
        + n
        + ", beat the SMA rule "
        + str(beat_sma)
        + " of "
        + n
        + ", average AI vs buy and hold "
        + format(total_delta / len(runs), "+.1f")
        + " pts"
    )


def clear_runs():
    if busy:
        return
    runs.clear()
    for iid in table.get_children():
        table.delete(iid)
    overall_label.config(text="")
    status_label.config(text="Cleared.")


# ---------- showing one run ----------


def table_selected(event):
    selected = table.selection()
    if len(selected) == 0:
        return
    show_run(runs[int(selected[0])])


def show_run(result):
    draw_account_chart(result)
    draw_signal_chart(result)
    draw_search_tab(result)
    fill_stats(result)
    rules_text.config(state="normal")
    rules_text.delete("1.0", "end")
    rules_text.insert(
        "1.0",
        "Latest retrain of the AI ("
        + result["settings"]["algorithm"]
        + ")\n\n"
        + ai_engine.describe_model(result["model"], result["settings"]),
    )
    rules_text.config(state="disabled")


def draw_account_chart(result):
    dates = result["test"].index
    ai = result["ai"]["values"]
    buyhold = result["buyhold"]["values"]
    delta = []
    for i in range(len(ai)):
        delta.append(ai[i] - buyhold[i])

    account_fig.clear()
    top = account_fig.add_subplot(2, 1, 1)
    top.plot(dates, ai, label="AI (" + result["settings"]["algorithm"] + ")")
    top.plot(dates, result["sma"]["values"], label="SMA20 > SMA50 rule")
    top.plot(dates, buyhold, label="Buy and hold")
    top.set_title(
        result["ticker"]
        + ": $"
        + format(ai_engine.START_MONEY, ",")
        + " from "
        + str(result["test_start"])
        + " to "
        + str(result["test_end"])
    )
    top.set_ylabel("Account value ($)")
    top.legend()

    bottom = account_fig.add_subplot(2, 1, 2, sharex=top)
    bottom.plot(dates, delta, color="purple")
    bottom.axhline(0, color="gray", linewidth=1)
    bottom.set_title("AI minus buy and hold (above 0 = AI is ahead)")
    bottom.set_ylabel("Delta ($)")
    account_fig.tight_layout()
    account_canvas.draw()


def draw_signal_chart(result):
    test = result["test"]
    dates = test.index
    probs = result["ai_probs"]
    threshold = result["settings"]["threshold"]

    # same rule as run_backtest: own the stock today if yesterday's signal said so
    held = [False]
    for i in range(1, len(probs)):
        held.append(probs[i - 1] > threshold)

    signal_fig.clear()
    top = signal_fig.add_subplot(2, 1, 1)
    top.plot(dates, test["Close"], color="black", linewidth=1, label="Price")
    # get_xaxis_transform makes the shading fill the whole height of the chart
    top.fill_between(
        dates,
        0,
        1,
        where=held,
        color="green",
        alpha=0.2,
        transform=top.get_xaxis_transform(),
        label="AI owns the stock",
    )
    top.set_title(
        result["ticker"]
        + " price and when the AI was in the market, "
        + str(result["test_start"])
        + " to "
        + str(result["test_end"])
    )
    top.set_ylabel("Price ($)")
    top.legend()

    bottom = signal_fig.add_subplot(2, 1, 2, sharex=top)
    percents = []
    for p in probs:
        percents.append(p * 100)
    bottom.plot(dates, percents, color="tab:blue")
    bottom.axhline(
        threshold * 100,
        color="red",
        linewidth=1,
        linestyle="--",
        label="buy line (" + str(int(threshold * 100)) + "%)",
    )
    bottom.set_title(
        "AI's chance the price is higher "
        + str(result["settings"]["lookahead"])
        + " days later"
    )
    bottom.set_ylabel("Chance up (%)")
    bottom.legend()
    signal_fig.tight_layout()
    signal_canvas.draw()


# stopping point tab: training vs validation accuracy for each tree depth, plus the full table
def draw_search_tab(result):
    search = result["search"]
    search_fig.clear()
    search_text.config(state="normal")
    search_text.delete("1.0", "end")
    if search is None:
        search_canvas.draw()
        search_text.insert(
            "1.0",
            "This run used a fixed max depth of "
            + str(result["settings"]["max_depth"])
            + ".\nTurn on 'Auto-pick tree size' in the AI settings and press Run to find the stopping point.",
        )
    else:
        ai_engine.draw_search(search_fig.add_subplot(1, 1, 1), result["ticker"], search)
        search_fig.tight_layout()
        search_canvas.draw()
        search_text.insert("1.0", ai_engine.describe_search(search))
    search_text.config(state="disabled")


def money_text(money):
    return "$" + format(money, ",.2f")


def delta_money_text(money):
    if money < 0:
        return "-" + money_text(-money)
    return "+" + money_text(money)


def auto_text(settings):
    if settings["auto_depth"]:
        return ", picked by the stopping point search"
    return ""


def fill_stats(result):
    for widget in stats_frame.winfo_children():
        widget.destroy()

    heading_font = ("Segoe UI", 11, "bold")
    big_font = ("Segoe UI", 14)

    # "Data used" box at the top: where the data came from and which dates were used
    data_box = ttk.LabelFrame(stats_frame, text="Data used", padding=6)
    data_box.grid(row=0, column=0, columnspan=4, sticky="we", padx=10, pady=(0, 8))
    data_lines = [
        "Source: Yahoo Finance daily prices (via yfinance), downloaded on "
        + result["downloaded_on"],
        "All data: "
        + str(result["data_start"])
        + " to "
        + str(result["data_end"])
        + " ("
        + format(result["data_days"], ",")
        + " trading days)",
        "AI training: starts "
        + str(result["train_start"])
        + ". Before each month of the test, the AI retrains on every day before that month, "
        + "so its training data grows as it goes.",
        "Backtest (test period): "
        + str(result["test_start"])
        + " to "
        + str(result["test_end"])
        + " ("
        + str(len(result["test"]))
        + " trading days, about 2 years). The AI never trained on these days before predicting them.",
    ]
    for i in range(len(data_lines)):
        ttk.Label(
            data_box, text=data_lines[i], font=("Segoe UI", 11), wraplength=700
        ).grid(row=i, column=0, sticky="w", pady=1)
    strategies = [
        ["AI", result["ai"]],
        ["SMA rule", result["sma"]],
        ["Buy and hold", result["buyhold"]],
    ]
    rows = ["Final money", "Return", "Max drop", "Trades", "Days in market"]

    for col in range(len(strategies)):
        ttk.Label(stats_frame, text=strategies[col][0], font=heading_font).grid(
            row=1, column=col + 1, padx=20, pady=6
        )
    for r in range(len(rows)):
        ttk.Label(stats_frame, text=rows[r], font=heading_font).grid(
            row=r + 2, column=0, sticky="w", padx=10, pady=4
        )

    days = len(result["test"])
    for col in range(len(strategies)):
        s = strategies[col][1]
        values = [
            money_text(s["money"]),
            signed(ai_engine.percent(s["money"]), "%"),
            str(s["drawdown"]) + "%",
            str(s["trades"]),
            str(s["days_held"]) + " / " + str(days),
        ]
        for r in range(len(values)):
            ttk.Label(stats_frame, text=values[r], font=big_font).grid(
                row=r + 2, column=col + 1, padx=20, pady=4
            )

    settings = result["settings"]
    lines = [
        "AI vs buy and hold: "
        + delta_money_text(result["delta_money"])
        + " ("
        + signed(result["delta_pct"], " pts")
        + ")",
        "AI accuracy: "
        + str(result["accuracy"])
        + "%   (always guessing 'up' = "
        + str(result["always_up"])
        + "%)",
        "Training accuracy: "
        + str(result["train_accuracy"])
        + "%  vs  test accuracy: "
        + str(result["accuracy"])
        + "%  (gap "
        + signed(result["overfit_gap"], " pts")
        + ")",
        result["overfit_note"],
        "AI retrained "
        + str(result["retrains"])
        + " times, every "
        + str(ai_engine.RETRAIN_EVERY)
        + " days",
        "",
        "Algorithm: " + settings["algorithm"],
        "Predicts "
        + str(settings["lookahead"])
        + " days ahead, buys when chance up > "
        + str(int(settings["threshold"] * 100))
        + "%",
        "Indicators: " + ", ".join(settings["features"]),
        "Max depth: "
        + str(settings["max_depth"])
        + ", min "
        + str(settings["min_days"])
        + " days per rule"
        + auto_text(settings)
        + " ("
        + str(ai_engine.N_TREES)
        + " trees in a forest)",
    ]

    for i in range(len(lines)):
        color = "black"
        if lines[i] == result["overfit_note"]:
            color = "#1a7f37"
            if lines[i].startswith("Overfitting"):
                color = "#c62828"
        ttk.Label(
            stats_frame, text=lines[i], font=("Segoe UI", 11), foreground=color
        ).grid(
            row=len(rows) + 3 + i, column=0, columnspan=4, sticky="w", padx=10, pady=1
        )


# ---------- saving ----------


# saves charts, rules and ai_summary.csv to results/, the same files ai_engine.py saves
# if a stock was run more than once, its newest run is saved
def save_results():
    if len(runs) == 0:
        status_label.config(text="Nothing to save yet, run a test first.")
        return
    os.makedirs("results/ai_test", exist_ok=True)
    os.makedirs("results/ai_rules", exist_ok=True)

    newest = {}
    for result in runs:
        newest[result["ticker"]] = result

    summary = []
    for ticker in newest:
        result = newest[ticker]
        ai_engine.save_plot(
            ticker,
            result["test"],
            result["ai"],
            result["sma"],
            result["buyhold"],
            result["settings"]["algorithm"],
        )
        f = open("results/ai_rules/" + ticker + "_ai_rules.txt", "w")
        f.write(ai_engine.describe_model(result["model"], result["settings"]))
        f.close()
        if result["search"] is not None:
            ai_engine.save_search_plot(ticker, result["search"])
        row = ai_engine.summary_row(result)
        row["ai_setup"] = (
            result["settings"]["algorithm"]
            + " ("
            + setup_label(result["settings"])
            + ")"
        )
        summary.append(row)

    pd.DataFrame(summary).to_csv("results/ai_test/ai_summary.csv", index=False)
    status_label.config(
        text="Saved "
        + str(len(summary))
        + " stocks to results/ (charts, rules and ai_summary.csv)"
    )


# ---------- window layout ----------

root = tk.Tk()
root.title("Keystone AI Trading Bot - Backtester")
root.geometry("1350x820")

# top bar
top_bar = ttk.Frame(root, padding=8)
top_bar.pack(side="top", fill="x")
ttk.Label(top_bar, text="Tickers:").pack(side="left")
ticker_entry = ttk.Entry(top_bar, width=30)
ticker_entry.insert(0, "AAPL MSFT TSLA")
ticker_entry.pack(side="left", padx=5)
ticker_entry.bind("<Return>", start_run)
run_button = ttk.Button(top_bar, text="Run", command=start_run)
run_button.pack(side="left", padx=5)
ttk.Button(top_bar, text="Save results", command=save_results).pack(side="left", padx=5)
ttk.Button(top_bar, text="Clear table", command=clear_runs).pack(side="left", padx=5)
status_label = ttk.Label(
    top_bar,
    text="Pick your AI settings, then press Run. First download of each stock takes a few seconds.",
)
status_label.pack(side="left", padx=15)

overall_label = ttk.Label(
    root, text="", padding=(8, 0, 8, 6), font=("Segoe UI", 10, "bold")
)
overall_label.pack(side="bottom", fill="x")

main = ttk.Frame(root, padding=(8, 0, 8, 0))
main.pack(side="top", fill="both", expand=True)

left = ttk.Frame(main, width=480)
left.pack(side="left", fill="y")
right = ttk.Frame(main)
right.pack(side="left", fill="both", expand=True, padx=(8, 0))

# settings panel
settings_box = ttk.LabelFrame(left, text="AI settings", padding=8)
settings_box.pack(side="top", fill="x")

ttk.Label(settings_box, text="Algorithm").grid(row=0, column=0, sticky="w", pady=2)
algorithm_var = tk.StringVar(value="Decision tree")
algorithm_menu = ttk.Combobox(
    settings_box,
    textvariable=algorithm_var,
    values=ai_engine.ALGORITHMS,
    state="readonly",
    width=22,
)
algorithm_menu.grid(row=0, column=1, columnspan=3, sticky="w", pady=2)
algorithm_menu.bind("<<ComboboxSelected>>", algorithm_changed)
algorithm_info = ttk.Label(settings_box, text="", wraplength=440, foreground="#555")
algorithm_info.grid(row=1, column=0, columnspan=4, sticky="w", pady=(0, 6))

depth_var = tk.StringVar()
lookahead_var = tk.StringVar()
threshold_var = tk.StringVar()

# [label, variable, lowest allowed, highest allowed]
fields = [
    ["Max depth (rule levels)", depth_var, 1, 20],
    ["Predict days ahead", lookahead_var, 1, 60],
    ["Buy if chance up above (%)", threshold_var, 1, 99],
]
for i in range(len(fields)):
    field = fields[i]
    # two settings per row to keep the panel short
    row = 2 + i // 2
    col = (i % 2) * 2
    ttk.Label(settings_box, text=field[0]).grid(
        row=row, column=col, sticky="w", pady=2, padx=(0, 4)
    )
    box = ttk.Spinbox(
        settings_box, from_=field[2], to=field[3], textvariable=field[1], width=6
    )
    box.grid(row=row, column=col + 1, sticky="w", pady=2, padx=(0, 12))

ttk.Label(settings_box, text="Indicators the AI can see:").grid(
    row=4, column=0, columnspan=4, sticky="w", pady=(8, 2)
)
feature_box = ttk.Frame(settings_box)
feature_box.grid(row=5, column=0, columnspan=4, sticky="w")
feature_vars = {}
for i in range(len(ai_engine.FEATURES)):
    name = ai_engine.FEATURES[i]
    feature_vars[name] = tk.BooleanVar(value=True)
    ttk.Checkbutton(feature_box, text=name, variable=feature_vars[name]).grid(
        row=i // 3, column=i % 3, sticky="w", padx=(0, 12)
    )

auto_depth_var = tk.BooleanVar(value=False)
ttk.Checkbutton(
    settings_box,
    text="Auto-pick tree size (find the stopping point on the 2 years before the test)",
    variable=auto_depth_var,
).grid(row=6, column=0, columnspan=4, sticky="w", pady=(8, 0))

ttk.Button(settings_box, text="Reset to defaults", command=reset_settings).grid(
    row=7, column=0, columnspan=2, sticky="w", pady=(8, 0)
)

# results table
table_box = ttk.LabelFrame(left, text="Results (click a row)", padding=4)
table_box.pack(side="top", fill="both", expand=True, pady=(8, 0))
columns = [
    "Stock",
    "Test period",
    "AI setup",
    "AI",
    "SMA",
    "B&H",
    "AI vs B&H",
    "Train / test acc",
    "Always up",
]
widths = [50, 110, 150, 55, 55, 55, 70, 100, 65]
table = ttk.Treeview(table_box, columns=columns, show="headings")
for i in range(len(columns)):
    table.heading(columns[i], text=columns[i])
    table.column(columns[i], width=widths[i], minwidth=widths[i], anchor="center")
table.column("AI setup", anchor="w")
table.tag_configure("ahead", foreground="#1a7f37")
table.tag_configure("behind", foreground="#c62828")
scroll = ttk.Scrollbar(table_box, orient="vertical", command=table.yview)
table.configure(yscrollcommand=scroll.set)
scroll.pack(side="right", fill="y")
table.pack(side="left", fill="both", expand=True)
table.bind("<<TreeviewSelect>>", table_selected)

# tabs on the right
tabs = ttk.Notebook(right)
tabs.pack(fill="both", expand=True)

account_tab = ttk.Frame(tabs)
signal_tab = ttk.Frame(tabs)
stats_frame = ttk.Frame(tabs, padding=10)
rules_tab = ttk.Frame(tabs)
search_tab = ttk.Frame(tabs)
tabs.add(account_tab, text="Account value")
tabs.add(signal_tab, text="Price & AI signals")
tabs.add(stats_frame, text="Stats")
tabs.add(rules_tab, text="What the AI learned")
tabs.add(search_tab, text="Stopping point")

# matplotlib figures drawn inside the window; the toolbar adds zoom and save buttons
account_fig = Figure(figsize=(8, 6))
account_canvas = FigureCanvasTkAgg(account_fig, master=account_tab)
NavigationToolbar2Tk(account_canvas, account_tab).pack(side="bottom", fill="x")
account_canvas.get_tk_widget().pack(fill="both", expand=True)

signal_fig = Figure(figsize=(8, 6))
signal_canvas = FigureCanvasTkAgg(signal_fig, master=signal_tab)
NavigationToolbar2Tk(signal_canvas, signal_tab).pack(side="bottom", fill="x")
signal_canvas.get_tk_widget().pack(fill="both", expand=True)

search_fig = Figure(figsize=(8, 4))
search_canvas = FigureCanvasTkAgg(search_fig, master=search_tab)
search_canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
search_text = tk.Text(search_tab, font=("Consolas", 10), wrap="none", height=14)
search_text.pack(side="bottom", fill="x")
search_text.config(state="disabled")

rules_text = tk.Text(rules_tab, font=("Consolas", 11), wrap="none")
rules_text.pack(fill="both", expand=True)
rules_text.config(state="disabled")

batch_errors = []
reset_settings()
root.mainloop()
