# Portfolio Optimizer: Markowitz vs. Genetic Algorithm

Compares classic mean-variance optimization with a genetic algorithm on 10 US stocks,
then tests every portfolio on recent data the optimizers never saw.

## Pipeline
Prices (Yahoo Finance) -> daily returns -> split: older 75% train / newest 25% test
-> estimate yearly returns and covariance from TRAIN only
-> optimize (closed-form min variance, SLSQP max Sharpe, genetic algorithm)
-> hold the weights through the TEST period -> compare

## Methods
- **Min variance (closed form):** w = Σ⁻¹1 / (1ᵀΣ⁻¹1), solved with np.linalg.solve
- **Max Sharpe (SLSQP):** scipy optimizer, no shorting, max 30% per stock
- **Genetic algorithm:** tournament selection, blend crossover, Gaussian mutation,
  elitism, and a repair step that keeps weights valid. Also supports "hold at most
  4 stocks," a constraint that's hard for gradient-based solvers

## Results (test period)
strategy,train_sharpe,test_annual_return,test_volatility,test_sharpe,test_max_drawdown
Equal weight,1.12,19.4%,14.7%,1.32,-13.9%
Min variance (closed form),0.75,27.3%,14.6%,1.87,-7.9%
Max Sharpe (SLSQP),1.42,21.7%,18.8%,1.15,-19.4%
Genetic algorithm,1.42,21.2%,18.9%,1.12,-19.5%
"GA, max 4 stocks",1.42,24.4%,18.8%,1.3,-19.5%

![Frontier](results/frontier.png)
![GA convergence](results/ga_convergence.png)
![Out of sample](results/out_of_sample.png)

## What I learned
The max-Sharpe portfolios (SLSQP and the GA) looked best on training data (Sharpe 1.42) but did worse than simply splitting money equally on unseen data (test Sharpe 1.12-1.15 vs. 1.32), and they had much deeper drawdowns because they concentrated in a few stocks.
Minimum variance had the worst training Sharpe (0.75) but the best test result: Sharpe 1.87 with a max drawdown of only -7.9%.

Why: max Sharpe depends on estimates of future returns, which are noisy, so it overfits what did well in the past. Minimum variance uses only the covariance matrix (how stocks move together), which is far more stable over time.
The GA and SLSQP reached the same training Sharpe with different weights, so many portfolios fit history almost equally well, and which "optimal" one wins out of sample is partly luck.

Next steps: walk-forward testing across several time periods, transaction costs, and allowing short positions (closed-form min-variance weights support them).

## Run it
pip install -r requirements.txt
python run.py
python -m pytest
