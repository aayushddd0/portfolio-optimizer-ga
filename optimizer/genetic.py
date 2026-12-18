"""Genetic algorithm that searches for the max-Sharpe portfolio."""

import numpy as np

from optimizer.markowitz import portfolio_stats


def repair(weights, max_weight: float = 1.0, max_assets: int | None = None) -> np.ndarray:
    """Turn any vector into valid weights: no negatives, sum to 1,
    none above max_weight, and at most max_assets stocks held."""
    w = np.clip(np.asarray(weights, dtype=float), 0, None)
    n = len(w)
    k = n if max_assets is None else min(max_assets, n)

    keep = np.zeros(n, dtype=bool)
    keep[np.argsort(w)[-k:]] = True          # the k largest weights stay
    w = np.where(keep, w, 0.0)
    if w.sum() == 0:
        w = keep.astype(float)
    w = w / w.sum()

    over = w > max_weight
    if over.any():
        excess = (w[over] - max_weight).sum()
        w[over] = max_weight
        room = np.where(keep, max_weight - w, 0.0)
        w = w + excess * room / room.sum()   # share the excess by available room
    return w


def tournament(population, scores, rng, k: int = 3):
    """Pick k random portfolios and return the best one."""
    picks = rng.choice(len(population), size=k, replace=False)
    return population[picks[np.argmax(scores[picks])]]


def run_ga(
    mu,
    cov,
    max_weight: float = 1.0,
    max_assets: int | None = None,
    pop_size: int = 100,
    generations: int = 200,
    mutation_rate: float = 0.3,
    mutation_scale: float = 0.05,
    elite: int = 2,
    seed: int = 42,
):
    """Return (best weights, best Sharpe in each generation)."""
    n = len(mu)
    k = n if max_assets is None else min(max_assets, n)
    if k * max_weight < 1:
        raise ValueError("max_weight x max_assets must be at least 1")
    rng = np.random.default_rng(seed)

    def fitness(w):
        return portfolio_stats(w, mu, cov)[2]

    population = [
        repair(rng.dirichlet(np.ones(n)), max_weight, max_assets) for _ in range(pop_size)
    ]
    history = []

    for _ in range(generations):
        scores = np.array([fitness(w) for w in population])
        order = np.argsort(scores)[::-1]
        history.append(float(scores[order[0]]))

        next_population = [population[i].copy() for i in order[:elite]]  # elitism
        while len(next_population) < pop_size:
            parent1 = tournament(population, scores, rng)
            parent2 = tournament(population, scores, rng)
            alpha = rng.random()
            child = alpha * parent1 + (1 - alpha) * parent2          # crossover
            if rng.random() < mutation_rate:
                child = child + rng.normal(0, mutation_scale, n)      # mutation
            next_population.append(repair(child, max_weight, max_assets))
        population = next_population

    scores = np.array([fitness(w) for w in population])
    return population[int(np.argmax(scores))], history