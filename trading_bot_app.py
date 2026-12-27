"""Window for the backtester: type tickers, pick the AI settings, press Run.

Start it with: python trading_bot_app.py
"""

import os
import threading
import tkinter as tk
from tkinter import ttk

import pandas as pd
from matplotlib import dates as mdates
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

import ai_engine

# one-line description shown under the algorithm menu
ALGORITHM_INFO = {
    "Decision tree": "Learns a few if/else rules from the indicators. Easy to read.",
    "Random forest": "Many decision trees, trained on random parts of the data, vote together.",
}


def read_int(var, name, low, high, errors):
    """Read one whole number from a settings box. Adds a message to errors if it's bad."""
    try:
        value = int(var.get())
    except (tk.TclError, ValueError):
        errors.append(f"{name} must be a whole number")
        return low
    if value < low or value > high:
        errors.append(f"{name} must be between {low} and {high}")
    return value


def setup_label(settings):
    """Short name for a run's AI settings, shown in the results table."""
    if settings["algorithm"] == "Decision tree":
        text = f"Tree, depth {settings['max_depth']}"
    else:
        text = f"Forest, depth {settings['max_depth']}"
    if settings.get("auto_depth"):
        text = text.replace("depth", "auto depth")

    # only mention the other settings when they're not the defaults
    defaults = ai_engine.default_settings()
    if settings["min_days"] != defaults["min_days"]:
        text += f", min {settings['min_days']}d"
    if settings["lookahead"] != defaults["lookahead"]:
        text += f", {settings['lookahead']}d ahead"
    if settings["threshold"] != defaults["threshold"]:
        text += f", buy >{round(settings['threshold'] * 100)}%"
    if len(settings["features"]) < len(ai_engine.FEATURES):
        text += f", {len(settings['features'])} indicators"
    return text


def search_note(settings):
    """Extra status text while the stopping point search runs."""
    if not settings["auto_depth"]:
        return ""
    if settings["algorithm"] == "Random forest":
        return ", finding the stopping point (forest search takes about 30 seconds)"
    return ", finding the stopping point"


def signed(value, end):
    """Text like "+4.2%" or "-1.0 pts"."""
    if value >= 0:
        return f"+{value}{end}"
    return str(value) + end


def money_text(money):
    return f"${money:,.2f}"


def delta_money_text(money):
    if money < 0:
        return f"-{money_text(-money)}"
    return f"+{money_text(money)}"


def auto_text(settings):
    if settings["auto_depth"]:
        return ", picked by the stopping point search"
    return ""


def tidy_dates(ax):
    """Fewer, shorter date labels, so they don't run into each other on small screens."""
    locator = mdates.AutoDateLocator(maxticks=7)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


class BacktesterApp:
    """The whole window: settings on the left, results and charts on the right."""

    def __init__(self, root):
        self.root = root
        self.runs = []  # every finished test this session, newest last
        self.messages = []  # filled by the background thread, read by check_worker()
        self.batch_errors = []  # problems from the current run, shown when it finishes
        self.busy = False

        root.title("Keystone AI Trading Bot - Backtester")
        # fit the window on small laptop screens, leaving room for the taskbar
        width = min(1350, root.winfo_screenwidth() - 40)
        height = min(820, root.winfo_screenheight() - 120)
        left_edge = (root.winfo_screenwidth() - width) // 2
        root.geometry(f"{width}x{height}+{left_edge}+20")
        self.build_top_bar()

        self.overall_label = ttk.Label(
            self.root, text="", padding=(8, 0, 8, 6), font=("Segoe UI", 10, "bold")
        )
        self.overall_label.pack(side="bottom", fill="x")

        main = ttk.Frame(self.root, padding=(8, 0, 8, 0))
        main.pack(side="top", fill="both", expand=True)

        left = ttk.Frame(main, width=480)
        left.pack(side="left", fill="y")
        right = ttk.Frame(main)
        right.pack(side="left", fill="both", expand=True, padx=(8, 0))

        self.build_settings(left)
        self.build_table(left)
        self.build_tabs(right)
        self.reset_settings()

    # ---------- building the window ----------

    def build_top_bar(self):
        top_bar = ttk.Frame(self.root, padding=8)
        top_bar.pack(side="top", fill="x")
        ttk.Label(top_bar, text="Tickers:").pack(side="left")
        self.ticker_entry = ttk.Entry(top_bar, width=30)
        self.ticker_entry.insert(0, "AAPL MSFT TSLA")
        self.ticker_entry.pack(side="left", padx=5)
        self.ticker_entry.bind("<Return>", self.start_run)
        self.run_button = ttk.Button(top_bar, text="Run", command=self.start_run)
        self.run_button.pack(side="left", padx=5)
        ttk.Button(top_bar, text="Save results", command=self.save_results).pack(
            side="left", padx=5
        )
        ttk.Button(top_bar, text="Clear table", command=self.clear_runs).pack(side="left", padx=5)
        self.status_label = ttk.Label(
            top_bar,
            text="Pick your AI settings, then press Run. "
            "First download of each stock takes a few seconds.",
        )
        self.status_label.pack(side="left", padx=15)

    def build_settings(self, left):
        settings_box = ttk.LabelFrame(left, text="AI settings", padding=8)
        settings_box.pack(side="top", fill="x")

        ttk.Label(settings_box, text="Algorithm").grid(row=0, column=0, sticky="w", pady=2)
        self.algorithm_var = tk.StringVar(value="Decision tree")
        algorithm_menu = ttk.Combobox(
            settings_box,
            textvariable=self.algorithm_var,
            values=ai_engine.ALGORITHMS,
            state="readonly",
            width=22,
        )
        algorithm_menu.grid(row=0, column=1, columnspan=3, sticky="w", pady=2)
        algorithm_menu.bind("<<ComboboxSelected>>", self.algorithm_changed)
        self.algorithm_info = ttk.Label(settings_box, text="", wraplength=440, foreground="#555")
        self.algorithm_info.grid(row=1, column=0, columnspan=4, sticky="w", pady=(0, 6))

        self.depth_var = tk.StringVar()
        self.lookahead_var = tk.StringVar()
        self.threshold_var = tk.StringVar()

        # [label, variable, lowest allowed, highest allowed]
        fields = [
            ["Max depth (rule levels)", self.depth_var, 1, 20],
            ["Predict days ahead", self.lookahead_var, 1, 60],
            ["Buy if chance up above (%)", self.threshold_var, 1, 99],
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
                settings_box,
                from_=field[2],
                to=field[3],
                textvariable=field[1],
                width=6,
            )
            box.grid(row=row, column=col + 1, sticky="w", pady=2, padx=(0, 12))

        ttk.Label(settings_box, text="Indicators the AI can see:").grid(
            row=4, column=0, columnspan=4, sticky="w", pady=(8, 2)
        )
        feature_box = ttk.Frame(settings_box)
        feature_box.grid(row=5, column=0, columnspan=4, sticky="w")
        self.feature_vars = {}
        for i in range(len(ai_engine.FEATURES)):
            name = ai_engine.FEATURES[i]
            self.feature_vars[name] = tk.BooleanVar(value=True)
            ttk.Checkbutton(feature_box, text=name, variable=self.feature_vars[name]).grid(
                row=i // 3, column=i % 3, sticky="w", padx=(0, 12)
            )

        self.auto_depth_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            settings_box,
            text="Auto-pick tree size (find the stopping point on the 2 years before the test)",
            variable=self.auto_depth_var,
        ).grid(row=6, column=0, columnspan=4, sticky="w", pady=(8, 0))

        ttk.Button(settings_box, text="Reset to defaults", command=self.reset_settings).grid(
            row=7, column=0, columnspan=2, sticky="w", pady=(8, 0)
        )

    def build_table(self, left):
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
        widths = [50, 130, 130, 50, 50, 50, 70, 100, 65]
        self.table = ttk.Treeview(table_box, columns=columns, show="headings")
        for i in range(len(columns)):
            self.table.heading(columns[i], text=columns[i])
            self.table.column(columns[i], width=widths[i], minwidth=widths[i], anchor="center")
        self.table.column("AI setup", anchor="w")
        self.table.tag_configure("ahead", foreground="#1a7f37")
        self.table.tag_configure("behind", foreground="#c62828")
        scroll = ttk.Scrollbar(table_box, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.table.pack(side="left", fill="both", expand=True)
        self.table.bind("<<TreeviewSelect>>", self.table_selected)

    def build_tabs(self, right):
        tabs = ttk.Notebook(right)
        tabs.pack(fill="both", expand=True)

        account_tab = ttk.Frame(tabs)
        signal_tab = ttk.Frame(tabs)
        self.stats_frame = ttk.Frame(tabs, padding=10)
        rules_tab = ttk.Frame(tabs)
        search_tab = ttk.Frame(tabs)
        tabs.add(account_tab, text="Account value")
        tabs.add(signal_tab, text="Price & AI signals")
        tabs.add(self.stats_frame, text="Stats")
        tabs.add(rules_tab, text="What the AI learned")
        tabs.add(search_tab, text="Stopping point")

        # matplotlib figures drawn inside the window; the toolbar adds zoom and save buttons
        self.account_fig = Figure(figsize=(8, 6))
        self.account_canvas = FigureCanvasTkAgg(self.account_fig, master=account_tab)
        NavigationToolbar2Tk(self.account_canvas, account_tab).pack(side="bottom", fill="x")
        self.account_canvas.get_tk_widget().pack(fill="both", expand=True)

        self.signal_fig = Figure(figsize=(8, 6))
        self.signal_canvas = FigureCanvasTkAgg(self.signal_fig, master=signal_tab)
        NavigationToolbar2Tk(self.signal_canvas, signal_tab).pack(side="bottom", fill="x")
        self.signal_canvas.get_tk_widget().pack(fill="both", expand=True)

        self.search_fig = Figure(figsize=(8, 4))
        self.search_canvas = FigureCanvasTkAgg(self.search_fig, master=search_tab)
        self.search_canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        self.search_text = tk.Text(search_tab, font=("Consolas", 10), wrap="none", height=14)
        self.search_text.pack(side="bottom", fill="x")
        self.search_text.config(state="disabled")

        self.rules_text = tk.Text(rules_tab, font=("Consolas", 11), wrap="none")
        self.rules_text.pack(fill="both", expand=True)
        self.rules_text.config(state="disabled")

    # ---------- settings ----------

    def read_settings(self):
        """Turn the settings panel into (settings for ai_engine.run_test, list of problems)."""
        errors = []
        settings = ai_engine.default_settings()
        settings["algorithm"] = self.algorithm_var.get()
        settings["max_depth"] = read_int(self.depth_var, "Max depth", 1, 20, errors)
        settings["lookahead"] = read_int(self.lookahead_var, "Predict days ahead", 1, 60, errors)
        settings["threshold"] = (
            read_int(self.threshold_var, "Buy if chance above", 1, 99, errors) / 100
        )

        features = []
        for name in ai_engine.FEATURES:
            if self.feature_vars[name].get():
                features.append(name)
        if len(features) == 0:
            errors.append("pick at least one indicator")
        settings["features"] = features
        settings["auto_depth"] = self.auto_depth_var.get()
        return settings, errors

    def reset_settings(self):
        defaults = ai_engine.default_settings()
        self.algorithm_var.set(defaults["algorithm"])
        self.depth_var.set(defaults["max_depth"])
        self.lookahead_var.set(defaults["lookahead"])
        self.threshold_var.set(round(defaults["threshold"] * 100))
        for name in ai_engine.FEATURES:
            self.feature_vars[name].set(True)
        self.auto_depth_var.set(defaults["auto_depth"])
        self.algorithm_changed(None)

    def algorithm_changed(self, event):
        """Show the description of the algorithm picked in the menu."""
        self.algorithm_info.config(text=ALGORITHM_INFO[self.algorithm_var.get()])

    # ---------- running tests ----------

    def worker(self, tickers, settings):
        """Test each ticker in a background thread, so the window doesn't freeze.

        tkinter only allows the main thread to touch the window, so this only adds messages
        that check_worker() picks up.
        """
        for i in range(len(tickers)):
            self.messages.append(
                [
                    "status",
                    f"Testing {tickers[i]}... ({i + 1} of {len(tickers)}){search_note(settings)}",
                ]
            )
            try:
                result = ai_engine.run_test(tickers[i], settings)
            except Exception as e:
                result = {"error": f"{tickers[i]}: {e}"}
            self.messages.append(["result", result])
        self.messages.append(["done", ""])

    def start_run(self, event=None):
        if self.busy:
            return
        tickers = self.ticker_entry.get().upper().replace(",", " ").split()
        if len(tickers) == 0:
            self.status_label.config(text="Type at least one ticker, like AAPL or NVDA MSFT")
            return
        settings, errors = self.read_settings()
        if len(errors) > 0:
            self.status_label.config(text=f"Settings problem: {'; '.join(errors)}")
            return

        self.busy = True
        self.batch_errors.clear()
        self.run_button.config(state="disabled")
        self.status_label.config(text="Starting...")
        thread = threading.Thread(target=self.worker, args=(tickers, settings), daemon=True)
        thread.start()
        self.root.after(200, self.check_worker)

    def check_worker(self):
        """Read the background thread's messages every 200 ms and update the window."""
        last_added = None
        while len(self.messages) > 0:
            message = self.messages.pop(0)
            kind = message[0]
            value = message[1]
            if kind == "status":
                self.status_label.config(text=value)
            elif kind == "result":
                if "error" in value:
                    self.batch_errors.append(value["error"])
                else:
                    self.runs.append(value)
                    last_added = len(self.runs) - 1
                    self.add_table_row(last_added)
            elif kind == "done":
                self.busy = False

        if last_added is not None:
            self.table.selection_set(str(last_added))
            self.table.see(str(last_added))
            self.update_overall()

        if self.busy:
            self.root.after(200, self.check_worker)
        else:
            self.run_button.config(state="normal")
            if len(self.batch_errors) > 0:
                self.status_label.config(text=f"Done, but: {'; '.join(self.batch_errors)}")
            else:
                # test period of the newest run (every stock downloaded together has the same dates)
                self.status_label.config(
                    text=f"Done. Tested on {self.runs[-1]['test_start']} to "
                    f"{self.runs[-1]['test_end']}. Click a row to see its results."
                )

    def add_table_row(self, index):
        result = self.runs[index]
        # short test period like "Dec 2024 - Dec 2026"
        period = f"{result['test_start']:%b %Y} - {result['test_end']:%b %Y}"
        values = [
            result["ticker"],
            period,
            setup_label(result["settings"]),
            signed(ai_engine.percent(result["ai"]["money"]), "%"),
            signed(ai_engine.percent(result["sma"]["money"]), "%"),
            signed(ai_engine.percent(result["buyhold"]["money"]), "%"),
            signed(result["delta_pct"], " pts"),
            f"{result['train_accuracy']}% / {result['accuracy']}%",
            f"{result['always_up']}%",
        ]
        tag = "behind"
        if result["delta_pct"] >= 0:
            tag = "ahead"
        self.table.insert("", "end", iid=str(index), values=values, tags=[tag])

    def update_overall(self):
        beat_buyhold = 0
        beat_sma = 0
        total_delta = 0
        for result in self.runs:
            if result["ai"]["money"] > result["buyhold"]["money"]:
                beat_buyhold += 1
            if result["ai"]["money"] > result["sma"]["money"]:
                beat_sma += 1
            total_delta += result["delta_pct"]
        n = str(len(self.runs))
        self.overall_label.config(
            text=f"All {n} runs: AI beat buy and hold {beat_buyhold} of {n}, "
            f"beat the SMA rule {beat_sma} of {n}, "
            f"average AI vs buy and hold {total_delta / len(self.runs):+.1f} pts"
        )

    def clear_runs(self):
        if self.busy:
            return
        self.runs.clear()
        for iid in self.table.get_children():
            self.table.delete(iid)
        self.overall_label.config(text="")
        self.status_label.config(text="Cleared.")

    # ---------- showing one run ----------

    def table_selected(self, event):
        selected = self.table.selection()
        if len(selected) == 0:
            return
        self.show_run(self.runs[int(selected[0])])

    def show_run(self, result):
        self.draw_account_chart(result)
        self.draw_signal_chart(result)
        self.draw_search_tab(result)
        self.fill_stats(result)
        self.rules_text.config(state="normal")
        self.rules_text.delete("1.0", "end")
        self.rules_text.insert(
            "1.0",
            f"Latest retrain of the AI ({result['settings']['algorithm']})\n\n"
            + ai_engine.describe_model(result["model"], result["settings"]),
        )
        self.rules_text.config(state="disabled")

    def draw_account_chart(self, result):
        dates = result["test"].index
        ai = result["ai"]["values"]
        buyhold = result["buyhold"]["values"]
        delta = []
        for i in range(len(ai)):
            delta.append(ai[i] - buyhold[i])

        self.account_fig.clear()
        top = self.account_fig.add_subplot(2, 1, 1)
        top.plot(dates, ai, label=f"AI ({result['settings']['algorithm']})")
        top.plot(dates, result["sma"]["values"], label="SMA20 > SMA50 rule")
        top.plot(dates, buyhold, label="Buy and hold")
        top.set_title(
            f"{result['ticker']}: ${ai_engine.START_MONEY:,} "
            f"from {result['test_start']} to {result['test_end']}"
        )
        top.set_ylabel("Account value ($)")
        top.legend()

        bottom = self.account_fig.add_subplot(2, 1, 2, sharex=top)
        bottom.plot(dates, delta, color="purple")
        bottom.axhline(0, color="gray", linewidth=1)
        bottom.set_title("AI minus buy and hold (above 0 = AI is ahead)")
        bottom.set_ylabel("Delta ($)")
        tidy_dates(bottom)
        self.account_fig.tight_layout()
        self.account_canvas.draw()

    def draw_signal_chart(self, result):
        test = result["test"]
        dates = test.index
        probs = result["ai_probs"]
        threshold = result["settings"]["threshold"]

        # same rule as run_backtest: own the stock today if yesterday's signal said so
        held = [False]
        for i in range(1, len(probs)):
            held.append(probs[i - 1] > threshold)

        self.signal_fig.clear()
        top = self.signal_fig.add_subplot(2, 1, 1)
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
            f"{result['ticker']} price and when the AI was in the market, "
            f"{result['test_start']} to {result['test_end']}"
        )
        top.set_ylabel("Price ($)")
        top.legend()

        bottom = self.signal_fig.add_subplot(2, 1, 2, sharex=top)
        percents = []
        for p in probs:
            percents.append(p * 100)
        bottom.plot(dates, percents, color="tab:blue")
        bottom.axhline(
            threshold * 100,
            color="red",
            linewidth=1,
            linestyle="--",
            label=f"buy line ({int(threshold * 100)}%)",
        )
        bottom.set_title(
            f"AI's chance the price is higher {result['settings']['lookahead']} days later"
        )
        bottom.set_ylabel("Chance up (%)")
        tidy_dates(bottom)
        bottom.legend()
        self.signal_fig.tight_layout()
        self.signal_canvas.draw()

    def draw_search_tab(self, result):
        """Training vs validation accuracy for each tree depth, plus the full table."""
        search = result["search"]
        self.search_fig.clear()
        self.search_text.config(state="normal")
        self.search_text.delete("1.0", "end")
        if search is None:
            self.search_canvas.draw()
            self.search_text.insert(
                "1.0",
                f"This run used a fixed max depth of {result['settings']['max_depth']}.\n"
                "Turn on 'Auto-pick tree size' in the AI settings and press Run "
                "to find the stopping point.",
            )
        else:
            ai_engine.draw_search(self.search_fig.add_subplot(1, 1, 1), result["ticker"], search)
            self.search_fig.tight_layout()
            self.search_canvas.draw()
            self.search_text.insert("1.0", ai_engine.describe_search(search))
        self.search_text.config(state="disabled")

    def fill_stats(self, result):
        for widget in self.stats_frame.winfo_children():
            widget.destroy()

        heading_font = ("Segoe UI", 11, "bold")
        big_font = ("Segoe UI", 14)

        # "Data used" box at the top: where the data came from and which dates were used
        data_box = ttk.LabelFrame(self.stats_frame, text="Data used", padding=6)
        data_box.grid(row=0, column=0, columnspan=4, sticky="we", padx=10, pady=(0, 8))
        data_lines = [
            "Source: Yahoo Finance daily prices (via yfinance), "
            + f"downloaded on {result['downloaded_on']}",
            f"All data: {result['data_start']} to {result['data_end']} "
            + f"({result['data_days']:,} trading days)",
            f"AI training: starts {result['train_start']}. Before each month of the test, "
            + "the AI retrains on every day before that month, so its training data keeps growing.",
            f"Backtest (test period): {result['test_start']} to {result['test_end']} "
            + f"({len(result['test'])} trading days, about 2 years). "
            + "The AI never trained on these days before predicting them.",
        ]
        for i in range(len(data_lines)):
            ttk.Label(data_box, text=data_lines[i], font=("Segoe UI", 11), wraplength=700).grid(
                row=i, column=0, sticky="w", pady=1
            )
        strategies = [
            ["AI", result["ai"]],
            ["SMA rule", result["sma"]],
            ["Buy and hold", result["buyhold"]],
        ]
        rows = ["Final money", "Return", "Max drop", "Trades", "Days in market"]

        for col in range(len(strategies)):
            ttk.Label(self.stats_frame, text=strategies[col][0], font=heading_font).grid(
                row=1, column=col + 1, padx=20, pady=6
            )
        for r in range(len(rows)):
            ttk.Label(self.stats_frame, text=rows[r], font=heading_font).grid(
                row=r + 2, column=0, sticky="w", padx=10, pady=4
            )

        days = len(result["test"])
        for col in range(len(strategies)):
            s = strategies[col][1]
            values = [
                money_text(s["money"]),
                signed(ai_engine.percent(s["money"]), "%"),
                f"{s['drawdown']}%",
                str(s["trades"]),
                f"{s['days_held']} / {days}",
            ]
            for r in range(len(values)):
                ttk.Label(self.stats_frame, text=values[r], font=big_font).grid(
                    row=r + 2, column=col + 1, padx=20, pady=4
                )

        settings = result["settings"]
        lines = [
            f"AI vs buy and hold: {delta_money_text(result['delta_money'])} "
            + f"({signed(result['delta_pct'], ' pts')})",
            f"AI accuracy: {result['accuracy']}%   "
            + f"(always guessing 'up' = {result['always_up']}%)",
            f"Training accuracy: {result['train_accuracy']}%  "
            + f"vs  test accuracy: {result['accuracy']}%  "
            + f"(gap {signed(result['overfit_gap'], ' pts')})",
            result["overfit_note"],
            f"AI retrained {result['retrains']} times, every {ai_engine.RETRAIN_EVERY} days",
            "",
            f"Algorithm: {settings['algorithm']}",
            f"Predicts {settings['lookahead']} days ahead, "
            + f"buys when chance up > {round(settings['threshold'] * 100)}%",
            f"Indicators: {', '.join(settings['features'])}",
            f"Max depth: {settings['max_depth']}, min {settings['min_days']} days per rule"
            + f"{auto_text(settings)} ({ai_engine.N_TREES} trees in a forest)",
        ]

        for i in range(len(lines)):
            color = "black"
            if lines[i] == result["overfit_note"]:
                color = "#1a7f37"
                if lines[i].startswith("Overfitting"):
                    color = "#c62828"
            ttk.Label(
                self.stats_frame, text=lines[i], font=("Segoe UI", 11), foreground=color
            ).grid(
                row=len(rows) + 3 + i,
                column=0,
                columnspan=4,
                sticky="w",
                padx=10,
                pady=1,
            )

    # ---------- saving ----------

    def save_results(self):
        """Save charts, rules and ai_summary.csv to results/, like ai_engine.py does.

        If a stock was run more than once, its newest run is saved.
        """
        if len(self.runs) == 0:
            self.status_label.config(text="Nothing to save yet, run a test first.")
            return
        os.makedirs("results/ai_test", exist_ok=True)
        os.makedirs("results/ai_rules", exist_ok=True)

        newest = {}
        for result in self.runs:
            newest[result["ticker"]] = result

        summary = []
        for ticker, result in newest.items():
            ai_engine.save_plot(
                ticker,
                result["test"],
                result["ai"],
                result["sma"],
                result["buyhold"],
                result["settings"]["algorithm"],
            )
            with open(f"results/ai_rules/{ticker}_ai_rules.txt", "w") as f:
                f.write(ai_engine.describe_model(result["model"], result["settings"]))
            if result["search"] is not None:
                ai_engine.save_search_plot(ticker, result["search"])
            row = ai_engine.summary_row(result)
            row["ai_setup"] = (
                f"{result['settings']['algorithm']} ({setup_label(result['settings'])})"
            )
            summary.append(row)

        pd.DataFrame(summary).to_csv("results/ai_test/ai_summary.csv", index=False)
        self.status_label.config(
            text=f"Saved {len(summary)} stocks to results/ (charts, rules and ai_summary.csv)"
        )


if __name__ == "__main__":
    window = tk.Tk()
    app = BacktesterApp(window)
    window.mainloop()
