"""Test portfolios on data they were NOT optimized on."""

import numpy as np
import pandas as pd

from optimizer.data import TRADING_DAYS


def split_returns(returns: pd.DataFrame, test_fraction: float = 0.25):
    """Older data for training, the most recent data for testing."""
    cut = int(len(returns) * (1 - test_fraction))
    return returns.iloc[:cut], returns.iloc[cut:]


def backtest(weights, returns: pd.DataFrame) -> dict:
    """Hold fixed weights through the period and measure the results."""
    daily = returns.to_numpy() @ weights
    growth = np.cumprod(1 + daily)              # value of $1 over time
    years = len(daily) / TRADING_DAYS
    annual_return = growth[-1] ** (1 / years) - 1
    volatility = daily.std() * np.sqrt(TRADING_DAYS)
    sharpe = annual_return / volatility if volatility > 0 else 0.0
    peak = np.maximum.accumulate(growth)
    max_drawdown = ((growth - peak) / peak).min()
    return {
        "annual_return": float(annual_return),
        "volatility": float(volatility),
        "sharpe": float(sharpe),
        "max_drawdown": float(max_drawdown),
        "growth": growth,
    }