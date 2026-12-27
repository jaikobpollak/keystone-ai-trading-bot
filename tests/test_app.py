import time
import tkinter as tk

import pytest

from trading_bot_app import BacktesterApp


@pytest.fixture
def app(fake_yahoo, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # so Save results doesn't write into the real results folder
    try:
        window = tk.Tk()
    except tk.TclError:
        pytest.skip("no screen to open a window on")
    yield BacktesterApp(window)
    window.destroy()


def press_run(app, tickers):
    app.ticker_entry.delete(0, "end")
    app.ticker_entry.insert(0, tickers)
    app.run_button.invoke()
    deadline = time.time() + 120
    while app.busy or str(app.run_button.cget("state")) == "disabled":
        assert time.time() < deadline, "the run never finished"
        app.root.update()
        time.sleep(0.02)


def test_run_and_save(app, tmp_path):
    press_run(app, "aapl, bad")
    assert [run["ticker"] for run in app.runs] == ["AAPL"]
    assert "no data found for BAD" in app.status_label.cget("text")

    app.save_results()
    assert (tmp_path / "results/ai_test/AAPL_ai_test.png").exists()
    assert (tmp_path / "results/ai_test/ai_summary.csv").exists()


def test_bad_settings_are_explained(app):
    app.depth_var.set("lots")
    app.run_button.invoke()
    assert "Max depth must be a whole number" in app.status_label.cget("text")
    assert not app.busy
