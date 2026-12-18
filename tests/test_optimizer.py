import numpy as np
import pandas as pd
import pytest

from optimizer.evaluate import backtest
from optimizer.genetic import repair, run_ga
from optimizer.markowitz import max_sharpe, min_variance_closed_form, portfolio_stats

MU = np.array([0.10, 0.12, 0.08, 0.15])
COV = np.diag([0.04, 0.05, 0.02, 0.09])


def test_repair_makes_valid_weights():
    w = repair([0.9, -0.2, 0.5, 0.1], max_weight=0.4)
    assert np.isclose(w.sum(), 1)
    assert (w >= 0).all()
    assert (w <= 0.4 + 1e-9).all()


def test_repair_limits_number_of_stocks():
    w = repair([0.3, 0.2, 0.1, 0.4], max_weight=0.6, max_assets=2)
    assert np.count_nonzero(w) <= 2


def test_closed_form_min_variance_known_answer():
    # uncorrelated assets: weights proportional to 1 / variance
    w = min_variance_closed_form(np.diag([0.04, 0.01]))
    assert np.allclose(w, [0.2, 0.8])


def test_max_sharpe_respects_limits():
    w = max_sharpe(MU, COV, max_weight=0.4)
    assert np.isclose(w.sum(), 1)
    assert (w <= 0.4 + 1e-6).all()


def test_impossible_max_weight_raises():
    with pytest.raises(ValueError):
        max_sharpe(MU, COV, max_weight=0.2)  # 4 x 0.2 < 100%


def test_ga_never_gets_worse():
    _, history = run_ga(MU, COV, generations=50)
    assert all(b >= a - 1e-12 for a, b in zip(history, history[1:]))


def test_ga_gets_close_to_slsqp():
    best_w, _ = run_ga(MU, COV, max_weight=0.4)
    ga_sharpe = portfolio_stats(best_w, MU, COV)[2]
    slsqp_sharpe = portfolio_stats(max_sharpe(MU, COV, max_weight=0.4), MU, COV)[2]
    assert ga_sharpe >= 0.97 * slsqp_sharpe


def test_backtest_constant_returns():
    returns = pd.DataFrame({"A": [0.001] * 252, "B": [0.001] * 252})
    result = backtest(np.array([0.5, 0.5]), returns)
    assert np.isclose(result["annual_return"], 1.001 ** 252 - 1)
    assert result["max_drawdown"] == 0