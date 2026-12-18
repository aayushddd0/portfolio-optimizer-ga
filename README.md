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
## What I learned
The outcomes were mixed in both the training and testing phases. The max-Sharpe portfolios (SLSQP and GA) were considered.
They did worse on unseen data than by splitting money, but did better on training data (Sharpe 1.42).
They also held the same number of stocks, but were deeper (1.12-1.15 vs. 1.32) because they were focused in a few stocks.
Meanwhile, the worst training Sharpe (0.75) had the best
The Sharpe of the test results is 1.87 and max drawdown was only -7.9%.

The explanation: max-Sharpe relies on predictions of future returns, which are highly volatile, and thus overfits to what did you do well in the past. The covariance matrix is used by only the min variance. A far more resilient over time is the correlation of movements of stocks (how stocks move together). Also, the GA and SLSQP found that in the same training Sharpe, and different performance of these portfolios in the test Sharpe.In the same training Sharpe and different performance of these portfolios in test Sharpe.
test data. That implies that a lot of portfolios perform nearly as well on the historical information and the “optimal” strategy is very hard to identify.
one is partly luck.

Next steps: Test on a variety of time periods (walk-forward), incorporate transaction costs, and review the
For short positions, they can be used: closed-form min variance weights.

## Run it
pip install -r requirements.txt
python run.py
python -m pytest