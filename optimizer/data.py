"""Download prices and turn them into annual return and risk estimates."""

import pandas as pd
import yfinance as yf

TRADING_DAYS = 252


def download_prices(tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Daily closing prices, one column per ticker. Drops days with missing data."""
    data = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    if data.empty:
        raise ValueError(f"No price data for {tickers}")
    close = data["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(name=tickers[0])
    return close.dropna()


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Percent change from one day to the next."""
    return prices.pct_change().dropna()


def annualize(returns: pd.DataFrame):
    """Expected yearly return of each stock (mu) and the covariance matrix (cov)."""
    mu = returns.mean().to_numpy() * TRADING_DAYS
    cov = returns.cov().to_numpy() * TRADING_DAYS
    return mu, cov