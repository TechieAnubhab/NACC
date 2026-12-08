"""Genetic Algorithm (GA) for unsupervised feature selection."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from nacc.config import GA_CONFIG


def evaluate_feature_subset_fitness(
    X: np.ndarray,
    feature_mask: np.ndarray,
    min_features: int = 5,
    alpha: float = 0.7,
    beta: float = 0.3,
    pca_components: int = 30,
    max_k: int = 6,
    random_state: int = 42,
) -> float:
    """Compute unsupervised clustering + feature-reduction fitness for a binary mask."""
    selected = np.flatnonzero(feature_mask)
    if len(selected) < min_features:
        return -1.0

    X_sel = X[:, selected]
    n_comp = min(pca_components, X_sel.shape[0] - 1, X_sel.shape[1])
    if n_comp < 2:
        return -1.0

    solver = "randomized" if (X_sel.shape[1] > 200 and n_comp < min(X_sel.shape)) else "auto"
    X_red = PCA(n_components=n_comp, svd_solver=solver, random_state=random_state).fit_transform(X_sel)
    upper_k = min(max_k, len(X_red) - 1)
    best_quality = -1.0
    for k in range(2, upper_k + 1):
        labels = KMeans(n_clusters=k, random_state=random_state, n_init=10).fit_predict(X_red)
        if len(np.unique(labels)) < 2:
            continue
        score = silhouette_score(X_red, labels)
        if score > best_quality:
            best_quality = float(score)

    if best_quality < 0:
        return -1.0

    reduction = 1.0 - (len(selected) / X.shape[1])
    return float(alpha * best_quality + beta * reduction)


def run_ga_feature_selection(
    X: np.ndarray,
    feature_names: list[str],
    population_size: int = GA_CONFIG["population_size"],
    generations: int = GA_CONFIG["generations"],
    mutation_rate: float = GA_CONFIG["mutation_rate"],
    crossover_rate: float = GA_CONFIG["crossover_rate"],
    min_features: int = GA_CONFIG["min_features"],
    alpha: float = GA_CONFIG["alpha"],
    beta: float = GA_CONFIG["beta"],
    selection_ratio: float = 0.10,
    random_state: int = 42,
) -> Tuple[list[str], list[Dict[str, float]]]:
    """Run GA feature selection and return (selected_feature_names, history)."""
    rng = np.random.default_rng(random_state)
    n_features = X.shape[1]
    n_init_sel = max(min_features, int(n_features * selection_ratio))

    population = np.zeros((population_size, n_features), dtype=int)
    for i in range(population_size):
        idx = rng.choice(n_features, size=min(n_init_sel, n_features), replace=False)
        population[i, idx] = 1

    history: list[Dict[str, float]] = []
    best_mask = population[0].copy()
    best_fitness = -np.inf

    for gen in range(generations):
        fitness_scores = np.array([
            evaluate_feature_subset_fitness(
                X, ind, min_features=min_features, alpha=alpha, beta=beta, random_state=random_state
            )
            for ind in population
        ])

        gen_best_idx = int(np.argmax(fitness_scores))
        if fitness_scores[gen_best_idx] > best_fitness:
            best_fitness = float(fitness_scores[gen_best_idx])
            best_mask = population[gen_best_idx].copy()

        history.append({
            "generation": gen + 1,
            "best_fitness": float(best_fitness),
            "mean_fitness": float(np.mean(fitness_scores)),
            "n_selected": int(best_mask.sum()),
        })

        # Elitism: preserve best individual
        next_pop = [best_mask.copy()]
        while len(next_pop) < population_size:
            # Tournament selection (k=3)
            p1_cand = rng.choice(population_size, size=min(3, population_size), replace=False)
            p2_cand = rng.choice(population_size, size=min(3, population_size), replace=False)
            p1 = population[p1_cand[int(np.argmax(fitness_scores[p1_cand]))]].copy()
            p2 = population[p2_cand[int(np.argmax(fitness_scores[p2_cand]))]].copy()

            if rng.random() < crossover_rate and n_features > 1:
                pt = int(rng.integers(1, n_features))
                c1 = np.concatenate([p1[:pt], p2[pt:]])
                c2 = np.concatenate([p2[:pt], p1[pt:]])
            else:
                c1, c2 = p1, p2

            for child in (c1, c2):
                mut_mask = rng.random(n_features) < mutation_rate
                child[mut_mask] = 1 - child[mut_mask]
                if child.sum() < min_features:
                    zero_idx = np.flatnonzero(child == 0)
                    need = min(min_features - int(child.sum()), len(zero_idx))
                    if need > 0:
                        child[rng.choice(zero_idx, size=need, replace=False)] = 1
                next_pop.append(child)
                if len(next_pop) >= population_size:
                    break

        population = np.array(next_pop[:population_size], dtype=int)

    selected_names = [feature_names[i] for i in np.flatnonzero(best_mask)]
    return selected_names, history
