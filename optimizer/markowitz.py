"""Classic mean-variance (Markowitz) portfolio optimization."""

import numpy as np
from scipy.optimize import minimize


def portfolio_stats(weights, mu, cov, risk_free: float = 0.0):
    """Return (expected return, volatility, Sharpe ratio) for a set of weights."""
    ret = float(weights @ mu)
    vol = float(np.sqrt(weights @ cov @ weights))
    sharpe = (ret - risk_free) / vol if vol > 0 else 0.0
    return ret, vol, sharpe


def min_variance_closed_form(cov) -> np.ndarray:
    """Lowest-risk portfolio, solved exactly with linear algebra.
    w = inv(cov) @ 1 / (1^T @ inv(cov) @ 1). Allows negative weights (short selling)."""
    ones = np.ones(len(cov))
    x = np.linalg.solve(cov, ones)  # solves cov @ x = 1, safer than computing an inverse
    return x / x.sum()


def max_sharpe(mu, cov, max_weight: float = 1.0, risk_free: float = 0.0) -> np.ndarray:
    """Best return per unit of risk. No shorting, each stock capped at max_weight."""
    n = len(mu)
    if max_weight * n < 1:
        raise ValueError("max_weight too small: weights can't add up to 100%")

    def negative_sharpe(w):
        return -portfolio_stats(w, mu, cov, risk_free)[2]

    result = minimize(
        negative_sharpe,
        x0=np.full(n, 1 / n),
        method="SLSQP",
        bounds=[(0.0, max_weight)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
    )
    if not result.success:
        raise RuntimeError(f"Optimizer failed: {result.message}")
    w = np.clip(result.x, 0, None)
    return w / w.sum()