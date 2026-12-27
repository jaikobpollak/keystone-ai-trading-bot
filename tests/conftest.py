import numpy as np
import pandas as pd
import pytest

import ai_engine


def make_prices(days=2514, seed=1):
    """Made-up daily prices in the same shape yfinance returns, so tests don't need internet."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.018, days)))
    return pd.DataFrame(
        {
            "Close": close,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Open": close,
            "Volume": rng.integers(10_000_000, 90_000_000, days),
        },
        index=pd.bdate_range(end="2026-12-14", periods=days, name="Date"),
    )


@pytest.fixture
def prices():
    return make_prices()


@pytest.fixture
def fake_yahoo(monkeypatch):
    """Replaces the Yahoo download. "BAD" has no data and "NEW" has only 1 year of prices."""

    def download(ticker, **kwargs):
        if ticker == "BAD":
            return pd.DataFrame()
        df = make_prices(days=252 if ticker == "NEW" else 2514, seed=len(ticker))
        df.columns = pd.MultiIndex.from_product([df.columns, [ticker]])
        return df

    monkeypatch.setattr(ai_engine.yf, "download", download)
    monkeypatch.setattr(ai_engine, "downloaded", {})
    monkeypatch.setattr(ai_engine, "download_dates", {})
