"""Run the full comparison. Usage: python run.py"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from optimizer.data import annualize, daily_returns, download_prices
from optimizer.evaluate import backtest, split_returns
from optimizer.genetic import run_ga
from optimizer.markowitz import max_sharpe, min_variance_closed_form, portfolio_stats

TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN", "JPM", "JNJ", "XOM", "KO", "WMT", "UNH"]
START = "2020-01-01"
MAX_WEIGHT = 0.30
MAX_ASSETS = 4
RESULTS = Path("results")


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    print("Downloading prices...")
    returns = daily_returns(download_prices(TICKERS, start=START))
    tickers = list(returns.columns)
    n = len(tickers)
    train, test = split_returns(returns)
    print(f"Train: {train.index[0].date()} to {train.index[-1].date()}")
    print(f"Test:  {test.index[0].date()} to {test.index[-1].date()}")

    mu, cov = annualize(train)
    print("Running genetic algorithms...")
    ga_w, ga_history = run_ga(mu, cov, max_weight=MAX_WEIGHT)
    ga_k_w, ga_k_history = run_ga(mu, cov, max_weight=MAX_WEIGHT, max_assets=MAX_ASSETS)

    strategies = {
        "Equal weight": np.full(n, 1 / n),
        "Min variance (closed form)": min_variance_closed_form(cov),
        "Max Sharpe (SLSQP)": max_sharpe(mu, cov, max_weight=MAX_WEIGHT),
        "Genetic algorithm": ga_w,
        f"GA, max {MAX_ASSETS} stocks": ga_k_w,
    }

    weights_table = pd.DataFrame(strategies, index=tickers).round(3)
    print("\nWeights:\n", weights_table)
    weights_table.to_csv(RESULTS / "weights.csv")

    rows, tests = [], {}
    for name, w in strategies.items():
        train_sharpe = portfolio_stats(w, mu, cov)[2]
        result = backtest(w, test)
        tests[name] = result
        rows.append({
            "strategy": name,
            "train_sharpe": round(train_sharpe, 2),
            "test_annual_return": f"{result['annual_return']:.1%}",
            "test_volatility": f"{result['volatility']:.1%}",
            "test_sharpe": round(result["sharpe"], 2),
            "test_max_drawdown": f"{result['max_drawdown']:.1%}",
        })
    summary = pd.DataFrame(rows).set_index("strategy")
    print("\nResults:\n", summary)
    summary.to_csv(RESULTS / "summary.csv")

    # Chart 1: random portfolios vs optimized ones
    rng = np.random.default_rng(0)
    random_stats = np.array(
        [portfolio_stats(w, mu, cov) for w in rng.dirichlet(np.ones(n), size=3000)]
    )
    plt.figure(figsize=(8, 6))
    plt.scatter(random_stats[:, 1], random_stats[:, 0], c=random_stats[:, 2], s=5, cmap="viridis")
    plt.colorbar(label="Sharpe ratio")
    for name, w in strategies.items():
        r, v, _ = portfolio_stats(w, mu, cov)
        plt.scatter(v, r, marker="*", s=200, label=name)
    plt.xlabel("Volatility (yearly)")
    plt.ylabel("Expected return (yearly)")
    plt.title("Random portfolios vs. optimized (training period)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(RESULTS / "frontier.png", dpi=150)
    plt.close()

    # Chart 2: how the GA improves over generations
    plt.figure(figsize=(8, 5))
    plt.plot(ga_history, label="Genetic algorithm")
    plt.plot(ga_k_history, label=f"GA, max {MAX_ASSETS} stocks")
    slsqp_sharpe = portfolio_stats(strategies["Max Sharpe (SLSQP)"], mu, cov)[2]
    plt.axhline(slsqp_sharpe, color="gray", linestyle="--", label="SLSQP optimum")
    plt.xlabel("Generation")
    plt.ylabel("Best Sharpe ratio")
    plt.title("Genetic algorithm convergence")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "ga_convergence.png", dpi=150)
    plt.close()

    # Chart 3: out-of-sample growth of $1
    plt.figure(figsize=(9, 5))
    for name, result in tests.items():
        plt.plot(test.index, result["growth"], label=name)
    plt.ylabel("Growth of $1")
    plt.title("Out-of-sample test (data the optimizers never saw)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(RESULTS / "out_of_sample.png", dpi=150)
    plt.close()

    print("\nSaved tables and charts to results/")


if __name__ == "__main__":
    main()